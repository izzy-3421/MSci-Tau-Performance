import os
import json
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import roc_auc_score
import wandb
import argparse
from tau_ParT import ParticleTransformer
from tauhelpers import extract_wandb_run_id, get_model_ckpt
from train_part_data_tau import CombinedJetDataLoader
from warmup_cosine_lr_tau import WarmupCosineSchedulerWithRestarts

torch.manual_seed(42)
np.random.seed(42)


# --- Training Helper ---
def run_training(config_path):
    # 1. Load Configuration
    with open(config_path, "r") as f:
        cfg = json.load(f)

    restart = cfg["training"]["restart"]
    # 2. Initialize WandB
    if restart:
        run_id = extract_wandb_run_id(cfg["training"]["wandb_run_path"])
    else:
        run_id = None
    wandb.init(
        project="L1-BTagging-ParT",
        config=cfg,
        name=cfg["exp_name"],
        id=run_id,
        resume="allow",
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # 3. Prepare Data
    combined_loader = CombinedJetDataLoader(
        pf_data_path=cfg["training"]["data"]["pf_data_path"],
        puppi_data_path=cfg["training"]["data"]["puppi_data_path"],
        val_split=cfg["training"]["data"]["val_split"],
        batch_size=cfg["training"]["batch_size"],
        match_mode=cfg["training"]["data"]["match_mode"],
        num_workers=cfg["training"]["data"]["num_workers"],
        random_state=42, task = "regression"
    )
    if cfg["training"]["data"]["use_dataset"] == "pf":
        print("\nUsing PF dataset for training.")
        (
            train_loader,
            train_indices,
            val_loader,
            val_indices,
            train_labels,
            val_labels,
        ) = combined_loader.get_pf_loaders(shuffle=True)
    elif cfg["training"]["data"]["use_dataset"] == "puppi":
        print("\nUsing PUPPI dataset for training.")
        (
            train_loader,
            train_indices,
            val_loader,
            val_indices,
            train_labels,
            val_labels,
        ) = combined_loader.get_puppi_loaders(shuffle=True)
    print(
        f"Data loaders prepared with {len(train_loader.dataset)} training samples and {len(val_loader.dataset)} validation samples."
    )

    # 4. Initialize Particle Transformer
    model = ParticleTransformer(
        input_dim=cfg["input_dim"],
        embed_dim=cfg["model"]["embed_dim"],
        num_heads=cfg["model"]["num_heads"],
        num_layers=cfg["model"]["num_layers"],
        num_cls_layers=cfg["model"]["num_cls_layers"],
        dropout=cfg["model"]["dropout"],
        num_classes=cfg["model"]["num_classes"],
    ).to(device)
    print("Model loaded.")

    # 5. Optimiser & Scheduler
    optimiser = optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["optimiser"]["lr"],
        weight_decay=cfg["training"]["optimiser"]["weight_decay"],
        eps=1e-10,
    )
    print("Optimiser initialised.")

    if restart:
        # if config["wandb"]["load_from_artifact"]:
        artifact_path = f"{cfg['wandb']['entity']}/{cfg['wandb']['project']}/{cfg['wandb']['artifact_name']}:{cfg['wandb']['ckpt_type']}"
        artifact = wandb.use_artifact(
            artifact_path,
            type="model",
        )
        artifact_dir = artifact.download()
        print(f"Model artifact downloaded from W&B: {artifact_dir}")
        if os.path.exists(artifact_dir):
            checkpoint_dir = os.path.join(artifact_dir, os.listdir(artifact_dir)[0])
            checkpoint = torch.load(
                checkpoint_dir, map_location=device, weights_only=False
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(device)
            optimiser.load_state_dict(checkpoint["optimiser_state_dict"])
            print("Model, and optimiser state loaded from W&B artifact")
        else:
            print(
                f"Artifact directory {artifact_dir} does not exist. Skipping loading from artifact."
            )
        print("Model state dict loaded.")

    print(f"Model Parameters: {sum(p.numel() for p in model.parameters())}")
    wandb.watch(model, log="gradients")

    scheduler = WarmupCosineSchedulerWithRestarts(
        optimiser,
        warmup_epochs=cfg["training"]["scheduler"]["warmup_epochs"],
        total_epochs=cfg["training"]["scheduler"]["total_epochs"],
        min_lr=cfg["training"]["scheduler"]["min_lr"],
        red_fac=cfg["training"]["scheduler"]["red_fac"],
        last_epoch=cfg["training"]["last_epoch_in_prev_run"] if restart else -1,
    )
    # scheduler = optim.lr_scheduler.CosineAnnealingLR(
    #     optimiser, T_max=cfg["training"]["epochs"] * 1.5
    # )

    # Calculate pos_weight from training subset labels
    criterion = nn.MSELoss(reduction="none")  # Huber loss (recommended)
    print("Criterion initialised: MSELoss")

    # # AMP Scaler for faster training
    # scaler = torch.amp.GradScaler(enabled=cfg["training"]["use_amp"])

    # --- Training Loop ---
    best_val_mse = float("inf")
    start_epoch = 0 if restart is False else cfg["training"]["last_epoch_in_prev_run"]
    num_epochs = start_epoch + cfg["training"]["epochs"]
    print(f"Starting training from epoch {start_epoch} for {num_epochs} epochs.")
    for epoch in range(start_epoch, num_epochs):
        model.train()
        total_loss = 0

        train_outputs = []
        train_labels = []
        for X_batch, y_batch, mask_batch, weights, *_ in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            mask_batch = mask_batch.to(device)
            weights = weights.to(device)

            optimiser.zero_grad()

            outputs = model(X_batch, particle_mask=mask_batch)
            # Apply per-sample kinematic weights to the loss
            outputs = outputs.squeeze(-1)  # remove last dim
            y_batch = y_batch.float().squeeze(-1)

            per_sample_loss = criterion(outputs, y_batch)
            weighted_loss = per_sample_loss * weights
            loss = weighted_loss.mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimiser.step()

            total_loss += loss.item()

            train_outputs.append(outputs.detach().cpu().numpy())
            train_labels.append(y_batch.cpu().numpy())
        scheduler.step()

        avg_train_loss = total_loss / len(train_loader)
        train_mse = np.mean(
        (np.concatenate(train_outputs) - np.concatenate(train_labels)) ** 2
        )

        # Validation
        model.eval()
        all_preds, all_labels = [], []
        val_loss = 0

        with torch.no_grad():
            for X_batch, y_batch, mask_batch, weights, *_ in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                mask_batch = mask_batch.to(device)
                outputs = model(X_batch, particle_mask=mask_batch)
                # For validation, use unweighted loss (mean of per-sample losses)
                outputs = outputs.squeeze(-1)
                y_batch = y_batch.float()

                val_loss += criterion(outputs, y_batch).mean().item()

                all_preds.append(outputs.cpu().numpy())
                all_labels.append(y_batch.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_mse = np.mean(
        (np.concatenate(all_preds) - np.concatenate(all_labels)) ** 2
        )

        # Logging
        print(
            f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | Val MSE: {val_mse:.4f}"
        )
        train_metrics = {
            "train_loss": avg_train_loss,
            "train_mse": train_mse,
        }
        val_metrics = {
            "val_loss": avg_val_loss,
            "val_mse": val_mse,
        }
        epoch_metrics = {
            "epoch": epoch + 1,
            **train_metrics,
            **val_metrics,
            "lr": optimiser.param_groups[0]["lr"],
        }
        wandb.log(epoch_metrics)

        if epoch == start_epoch or val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(
                {
                    "config": cfg,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimiser_state_dict": optimiser.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": val_metrics["val_loss"],
                    "val_mse": val_metrics["val_mse"],
                },
                f"best_part_model_{wandb.run.id}.pth",
            )
            print(f"New best model saved with MSE: {best_val_mse:.4f}")
            best_artifact = wandb.Artifact(
                "best_model",
                type="model",
                description=f"Best model with MSE: {best_val_mse:.4f}",
                metadata={"epoch": epoch + 1, "val_mse": best_val_mse, "config": cfg},
            )
            best_artifact.add_file(f"best_part_model_{wandb.run.id}.pth")
            wandb.log_artifact(best_artifact, aliases=["best"])

        if (epoch + 1) % cfg["training"]["log_freq"] == 0:
            print(f"Saving periodic model at epoch {epoch+1}")
            torch.save(
                {
                    "config": cfg,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimiser_state_dict": optimiser.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": val_metrics["val_loss"],
                    "val_mse": val_metrics["val_mse"],
                },
                f"part_model_{wandb.run.id}_epoch_{epoch+1}.pth",
            )

            periodic_artifact = wandb.Artifact(
                "periodic_model",
                type="model",
                description=f"Model checkpoint at epoch {epoch+1} with MSE: {val_mse:.4f}",
                metadata={"epoch": epoch + 1, "val_mse": val_mse, "config": cfg},
            )
            periodic_artifact.add_file(f"part_model_{wandb.run.id}_epoch_{epoch+1}.pth")
            wandb.log_artifact(periodic_artifact, aliases=[f"epoch_{epoch+1}"])

    print(f"Training Complete. Best MSE: {best_val_mse:.4f}")
    print("Saving final model")


    output_dir = "/rds/general/user/al3622/home/tau-analysis/tau-analysis"
    os.makedirs(output_dir, exist_ok=True)

    # Define full save path
    save_path = os.path.join(output_dir, f"final_model_{wandb.run.id}.pth")

    print("Saving final model to:", save_path)
    torch.save(
        {
            "config": cfg,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimiser_state_dict": optimiser.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_loss": val_metrics["val_loss"],
            "val_mse": val_metrics["val_mse"],
        },
        save_path,
    )
    final_artifact = wandb.Artifact(
        "final_model",
        type="model",
        description=f"Final model after {num_epochs} epochs with MSE: {val_mse:.4f}",
        metadata={"epoch": num_epochs, "val_mse": val_mse, "config": cfg},
    )
    final_artifact.add_file(f"final_model_{wandb.run.id}.pth")
    wandb.log_artifact(final_artifact, aliases=["final"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="tau_reg_config.json")
    args = parser.parse_args()
    run_training(args.config)
