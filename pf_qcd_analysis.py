import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')
import os
import json 
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


from tau_ParT import ParticleTransformer
from train_part_data_tau import CombinedJetDataLoader
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.colors as colors

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Running on:", device)

# ------------------------------------------------
# Load config
# ------------------------------------------------
with open("/rds/general/user/al3622/home/tau-analysis/tau-analysis/tau_ParT_config.json") as f:
    cfg = json.load(f)

cfg["training"]["data"]["pf_data_path"] = "/rds/general/user/al3622/home/tau-analysis/tau-analysis/l1_tau_training_data_pf_qcd.npz"
cfg["training"]["data"]["puppi_data_path"] = "/rds/general/user/al3622/home/tau-analysis/tau-analysis/l1_tau_training_data_puppi1_qcd.npz"

# ------------------------------------------------
# Build model
# ------------------------------------------------
model = ParticleTransformer(
    input_dim=cfg["input_dim"],
    embed_dim=cfg["model"]["embed_dim"],
    num_heads=cfg["model"]["num_heads"],
    num_layers=cfg["model"]["num_layers"],
    num_cls_layers=cfg["model"]["num_cls_layers"],
    dropout=cfg["model"]["dropout"],
    num_classes=cfg["model"]["num_classes"],
).to(device)

state_dict = torch.load("part_weights_only_qcd_pf.pth", map_location=device) #part_weights_only_pf.pth and part_weights_only_qcd.pth
model.load_state_dict(state_dict)
model.eval()

print("Model loaded")

# ------------------------------------------------
# Load dataset
# ------------------------------------------------
combined_loader = CombinedJetDataLoader(
    pf_data_path=cfg["training"]["data"]["pf_data_path"],
    puppi_data_path=cfg["training"]["data"]["puppi_data_path"],
    val_split=cfg["training"]["data"]["val_split"],
    batch_size=512,
    match_mode=cfg["training"]["data"]["match_mode"],
    num_workers=1,
    random_state=42,
)

_, _, val_loader, _, _, _ = combined_loader.get_pf_loaders(shuffle=False)

print("Dataset ready")

# ------------------------------------------------
# Collect predictions
# ------------------------------------------------
scores_all = []
labels_all = []
weights_all = []
pt_all = []
eta_all = []

with torch.no_grad():

    for X_batch, y_batch, mask_batch, weights, qcd_weights, pt_batch, eta_batch in val_loader:

        X_batch = X_batch.to(device)
        mask_batch = mask_batch.to(device)

        outputs = model(X_batch, particle_mask=mask_batch)
        scores = torch.sigmoid(outputs)

        scores_all.append(scores.cpu().numpy().ravel())
        labels_all.append(y_batch.numpy().ravel())
        weights_all.append(weights.numpy().ravel())
        pt_all.append(pt_batch.numpy().ravel())
        eta_all.append(eta_batch.numpy().ravel())

scores = np.concatenate(scores_all)
labels = np.concatenate(labels_all)
weights = np.concatenate(weights_all)
pt = np.concatenate(pt_all)
eta = np.concatenate(eta_all)

print("Collected", len(scores), "jets")

# ------------------------------------------------
# ROC curve
# ------------------------------------------------
fpr, tpr, thresholds = roc_curve(labels, scores, sample_weight=weights)
auc = roc_auc_score(labels, scores, sample_weight=weights)

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
plt.xlabel("Mistag Rate")
plt.ylabel("Signal Efficiency")
plt.xscale("log")
plt.legend()
plt.grid(alpha=0.4)
plt.savefig("roc_curve.png")

np.savez("qcd_roc_pf_val.npz", fpr=fpr, tpr=tpr, auc=auc)

# ------------------------------------------------
# Score distribution
# ------------------------------------------------
plt.figure(figsize=(8,6))

plt.hist(scores[labels==1], bins=100, density=True,
         histtype="step", label="Signal")

plt.hist(scores[labels==0], bins=100, density=True,
         histtype="step", label="Background")

plt.xlabel("Classifier Score")
plt.ylabel("Normalized Events")
plt.legend()
plt.yscale("log")
plt.grid(alpha=0.4)
#plt.title(f"ParticleTransformer Score Distribution {cfg['training']['data']['use_dataset'].upper()}")

plt.savefig("score_distribution.png")

# ------------------------------------------------
# PT distribution
# ------------------------------------------------
pt_max = 500
signal_mask = (labels == 1) & (pt <= pt_max)
background_mask = (labels == 0) & (pt <= pt_max)

plt.figure(figsize=(8,6))

plt.hist(pt[signal_mask], bins=100, density=True,
         histtype="step", label="Signal")

plt.hist(pt[background_mask], bins=100, density=True,
         histtype="step", label="Background")

plt.xlabel("Jet $p_T$")
plt.ylabel("Events")
plt.yscale("log")
plt.legend()
plt.grid(alpha=0.4)
plt.title(f"Unweighted $p_T$ distribution {cfg['training']['data']['use_dataset'].upper()}")

plt.savefig("pt_distribution.png")

# ------------------------------------------------
# ETA distribution
# ------------------------------------------------
plt.figure(figsize=(8,6))

plt.hist(eta[labels==1], bins=100, density=True,
         histtype="step", label="Signal")

plt.hist(eta[labels==0], bins=100, density=True,
         histtype="step", label="Background")

plt.xlabel("Jet $\eta$")
plt.ylabel("Events")
plt.legend()
plt.grid(alpha=0.4)
plt.title(f"Unweighted $\eta$ distribution {cfg['training']['data']['use_dataset'].upper()}")

plt.savefig("eta_distribution.png")

print("All plots saved")


logpt = np.log10(pt)
pt_bins = np.linspace(np.log10(25), np.log10(300), 6)      # 10 pT bins from 20 to 500 GeV
eta_bins = np.linspace(-2.4, 2.4, 6)   # 10 eta bins

auc_map = np.full((len(pt_bins)-1, len(eta_bins)-1), np.nan)  # initialize
counts = np.zeros_like(auc_map)
sig_counts = np.zeros_like(auc_map)
bkg_counts = np.zeros_like(auc_map)

pt_centers = 0.5 * (pt_bins[1:] + pt_bins[:-1])
eta_centers = 0.5 * (eta_bins[1:] + eta_bins[:-1])

# Compute AUC in each bin
for i in range(len(pt_bins)-1):
    for j in range(len(eta_bins)-1):
        bin_mask = (
            (logpt >= pt_bins[i]) & (logpt < pt_bins[i+1]) &
            (eta >= eta_bins[j]) & (eta < eta_bins[j+1])
        )
        counts[i, j] = np.sum(bin_mask)

        if counts[i, j] < 200:
            continue

        bin_labels = labels[bin_mask]
        bin_scores = scores[bin_mask]
        bin_weights = weights[bin_mask]

        sig_counts[i, j] = np.sum(bin_labels == 1)
        bkg_counts[i, j] = np.sum(bin_labels == 0)

        if np.any(bin_labels==1) and np.any(bin_labels==0):
            auc_map[i, j] = roc_auc_score(bin_labels, bin_scores, sample_weight=bin_weights)

# ------------------------------------------------
# Plot using pcolormesh
# ------------------------------------------------
plt.figure(figsize=(8, 6))
mesh = plt.pcolormesh(
    pt_bins,
    eta_bins,
    auc_map.T,   # transpose to align axes
    cmap="viridis",
    vmin=0.5,
    vmax=1.0,
    shading="auto"
)

plt.xlabel("log10(pT) [GeV]")
plt.ylabel("η")
plt.title("Particle Transformer PF Tau Tagger AUC")
cbar = plt.colorbar(mesh)
cbar.set_label("AUC")

# Annotate AUC values at bin centers
for i, pt_c in enumerate(pt_centers):
    for j, eta_c in enumerate(eta_centers):
        auc_value = auc_map[i, j]
        n = int(counts[i, j])

        ns = int(sig_counts[i, j])
        nb = int(bkg_counts[i, j])

        if np.isnan(auc_value):
            text = f"N={n}\nS={ns} B={nb}"
        else:
            text = f"{auc_value:.2f}\nS={ns} B={nb}"


        plt.text(
            pt_c,
            eta_c,
            text,
            ha="center",
            va="center",
            color="black",
            fontsize=8
        )

#plt.xscale("log")
plt.tight_layout()
plt.savefig("auc_heatmap_pf_val_pcolormesh.png")

mask = (pt>20)&(pt<500)
plt.figure(figsize=(8,6))

plt.hist2d(
    pt[mask],
    scores[mask],
    bins=[50, 50],
    norm=colors.LogNorm()   # very important!
)

plt.xlabel("Jet $p_T$ [GeV]")
plt.ylabel("Classifier score")
#plt.title("Score vs $p_T$")
plt.grid(alpha=0.4)
plt.colorbar(label="Counts (log scale)")
plt.savefig("score_vs_pt_pf.png")


plt.figure(figsize=(8,6))

plt.hist2d(
    eta[(eta>-2.4)&(eta<2.4)],
    scores[(eta>-2.4)&(eta<2.4)],
    bins=[50, 50],
    norm=colors.LogNorm()   # very important!
)

plt.xlabel("Jet $\eta$")
plt.ylabel("Classifier score")
#plt.title("Score vs $p_T$")
plt.grid(alpha=0.4)
plt.colorbar(label="Counts (log scale)")
plt.savefig("score_vs_eta_pf.png")

np.savez("plotting_pf.npz",scores=scores,
    labels=labels,
    weights=weights,
    pt=pt,
    eta=eta)