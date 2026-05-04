import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import json

# ----------------------------
# CONFIG
# ----------------------------
DATA_FILE = "/rds/general/user/al3622/home/tau-analysis/tau-analysis/l1_tau_training_data_pf_qcd.npz"
MODEL_FILE = "/rds/general/user/al3622/home/tau-analysis/tau-analysis/part_weights_only_qcd_pf.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
with open("/rds/general/user/al3622/home/tau-analysis/tau-analysis/tau_ParT_config.json") as f:
    cfg = json.load(f)
# Feature names (match your feature order!)
FEATURE_NAMES = [
    "pt", "eta", "phi", "charge",
    "mass", "dxy", "z0", "log_pt_rel",
    "deta", "dphi", "puppiWeight", "log_dr",
    "id_0", "id_1", "id_2", "id_3", "id_4"
]
ID_FEATURES = [i for i, name in enumerate(FEATURE_NAMES) if name.startswith("id_")]
NON_ID_FEATURES = [i for i in range(len(FEATURE_NAMES)) if i not in ID_FEATURES]
BATCH_SIZE = 256
# ----------------------------
# LOAD DATA
# ----------------------------
data = np.load(DATA_FILE)

X = data["x"]
y = data["y"]
mask = data["mask"]

# Convert to torch
X = torch.tensor(X, dtype=torch.float32)#.to(DEVICE)
mask = torch.tensor(mask, dtype=torch.bool)#.to(DEVICE)
y = torch.tensor(y, dtype=torch.float32)#.to(DEVICE)

# ----------------------------
# LOAD MODEL
# ----------------------------
from tau_ParT import ParticleTransformer  # adjust to your model file

model = ParticleTransformer(input_dim=cfg["input_dim"],
        embed_dim=cfg["model"]["embed_dim"],
        num_heads=cfg["model"]["num_heads"],
        num_layers=cfg["model"]["num_layers"],
        num_cls_layers=cfg["model"]["num_cls_layers"],
        dropout=cfg["model"]["dropout"],
        num_classes=cfg["model"]["num_classes"],)
model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ----------------------------
# EVALUATION FUNCTION
# ----------------------------
# @torch.no_grad()
# def evaluate(model, X, mask, y, batch_size=1024):
#     preds = []

#     for i in range(0, len(X), batch_size):
#         xb = X[i:i+batch_size].to(DEVICE, non_blocking=True)
#         mb = mask[i:i+batch_size].to(DEVICE, non_blocking=True)

#         out = model(xb, mb)
#         preds.append(out.cpu().numpy())

#     preds = np.concatenate(preds)
#     return roc_auc_score(y.cpu().numpy(), preds)


# # ----------------------------
# # BASELINE PERFORMANCE
# # ----------------------------
# print("Computing baseline performance...")
# baseline_auc = evaluate(model, X, mask, y)
# print(f"Baseline AUC: {baseline_auc:.4f}")

# # ----------------------------
# # PERMUTATION IMPORTANCE
# # ----------------------------
# importances = []

# for f in tqdm(range(X.shape[-1]), desc="Permuting features"):

#     X_perm = X.clone()

#     # shuffle across jets
#     perm = torch.randperm(len(X))
#     X_perm[:, :, f] = X_perm[perm, :, f]

#     auc = evaluate(model, X_perm, mask, y)

#     importance = baseline_auc - auc
#     importances.append(importance)





@torch.no_grad()
def evaluate(model, X, mask, y, batch_size=256):
    preds = []

    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size].to(DEVICE, non_blocking=True)
        mb = mask[i:i+batch_size].to(DEVICE, non_blocking=True)

        out = model(xb, mb)
        preds.append(out.cpu())

        del xb, mb, out

    preds = torch.cat(preds).numpy()
    return roc_auc_score(y.numpy(), preds)


# ----------------------------
# PERMUTED EVALUATION
# ----------------------------
@torch.no_grad()
def evaluate_permuted(model, X, mask, y, feature_idx, perm, batch_size=256):
    preds = []

    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size].clone()   # small clone only
        mb = mask[i:i+batch_size]

        # apply global permutation slice
        xb[:, :, feature_idx] = X[perm[i:i+batch_size], :, feature_idx]

        xb = xb.to(DEVICE, non_blocking=True)
        mb = mb.to(DEVICE, non_blocking=True)

        out = model(xb, mb)
        preds.append(out.cpu())

        del xb, mb, out

    preds = torch.cat(preds).numpy()
    return roc_auc_score(y.numpy(), preds)


# ----------------------------
# BASELINE PERFORMANCE
# ----------------------------
print("Computing baseline performance...")
baseline_auc = evaluate(model, X, mask, y, BATCH_SIZE)
print(f"Baseline AUC: {baseline_auc:.4f}")

# ----------------------------
# PERMUTATION IMPORTANCE
# ----------------------------
importances = []

for f in tqdm(NON_ID_FEATURES, desc="Permuting features (no ID)"):

    # global permutation (important!)
    perm = torch.randperm(len(X))

    auc = evaluate_permuted(model, X, mask, y, f, perm, BATCH_SIZE)

    importance = baseline_auc - auc
    importances.append(importance)

    # helps long GPU jobs
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

output_file = "permutation_importance_results.npz"

np.savez(
    output_file,
    baseline_auc=baseline_auc,
    permutation_importances=importances,
    feature_names=np.array(FEATURE_NAMES)
)

# ----------------------------
# PLOT
# ----------------------------
importances = np.array(importances)

# Sort for nicer plot
sorted_idx = np.argsort(importances)
sorted_importances = importances[sorted_idx]
featurenames_noid = [FEATURE_NAMES[i] for i in NON_ID_FEATURES]
sorted_names = [featurenames_noid[i] for i in sorted_idx]

plt.figure(figsize=(8, 10))
plt.barh(sorted_names, sorted_importances)
plt.xlabel("AUC Drop (Importance)")
#plt.title("Feature Permutation Importance")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()


@torch.no_grad()
def evaluate_ablated(model, X, mask, y, feature_idx, baseline_value=0.0, batch_size=256):
    preds = []

    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size].clone()
        mb = mask[i:i+batch_size]

        # Ablate feature
        xb[:, :, feature_idx] = baseline_value

        xb = xb.to(DEVICE, non_blocking=True)
        mb = mb.to(DEVICE, non_blocking=True)

        out = model(xb, mb)
        preds.append(out.cpu())

        del xb, mb, out

    preds = torch.cat(preds).numpy()
    return roc_auc_score(y.numpy(), preds)

ablation_importances = []

for f in tqdm(NON_ID_FEATURES, desc="Ablating features (no ID)"):

    auc = evaluate_ablated(model, X, mask, y, f, baseline_value=0.0)

    importance = baseline_auc - auc
    ablation_importances.append(importance)

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

ablation_importances = np.array(ablation_importances)
sorted_idx = np.argsort(ablation_importances)
sorted_vals = ablation_importances[sorted_idx]
featurenames_noid = [FEATURE_NAMES[i] for i in NON_ID_FEATURES]
sorted_names = [featurenames_noid[i] for i in sorted_idx]

plt.figure(figsize=(8, 10))
plt.barh(sorted_names, sorted_vals)
plt.xlabel("AUC Drop (Ablation Importance)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("feature_ablation_importance.png", dpi=300)
plt.show()

output_file = "ablation_importance_results.npz"

np.savez(
    output_file,
    baseline_auc=baseline_auc,
    #permutation_importances=importances,
    ablation_importances=ablation_importances,
    feature_names=np.array(FEATURE_NAMES)
)