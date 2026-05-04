import json 
import glob
import numpy as np
import matplotlib.pyplot as plt
import awkward as ak
import os

from sklearn import metrics
import vector 
import matplotlib.colors as colors 
from sklearn.metrics import auc 
import warnings


from tauhelpers import load_and_prepare_data, select_gen_taus

plt.rcParams.update({ 'figure.figsize': (8, 6), 'axes.grid': True, 'grid.alpha': 0.6, 'grid.linestyle': '--', 'font.size': 14 })
warnings.filterwarnings("ignore", message="Passing an awkward array to a ufunc")
ak.behavior.update(vector.backends.awkward.behavior)

# --- 1. CONFIGURATION ---
# All user-changable settings are here.
with open("Higgstau.json", "r") as config_file:
    CONFIG = json.load(config_file)

# --- 2. DATA LOADING & PREPARATION FUNCTIONS ---


# --- 3. ANALYSIS FUNCTIONS ---
def match_gen_to_reco(gen_taus, reco_taus, matching_cone=0.3):
    gen_vec = gen_taus.vector[:, :, None]
    reco_vec = reco_taus.vector[:, None, :]

    # ΔR matrix: (events, ngen, nreco)
    dR = gen_vec.deltaR(reco_vec)

    # Closest reco to each gen
    idx_reco = ak.argmin(dR, axis=2)
    min_dR = ak.min(dR, axis=2)

    # Closest gen to each reco
    idx_gen = ak.argmin(dR, axis=1)
    gen_idx = ak.local_index(gen_taus, axis=1)

    # Mutual matching
    is_mutual = (gen_idx == idx_gen[idx_reco]) & (min_dR < matching_cone)

    # Build masks
    gen_matched = is_mutual
    matched_reco_idx = ak.where(is_mutual, idx_reco, -1)

    reco_idx = ak.local_index(reco_taus, axis=1)

    reco_matched = ak.any(
        reco_idx[:, None, :] == matched_reco_idx[:, :, None],
        axis=1
    )

    return gen_matched, reco_matched




def tau_id_roc(reco_taus, reco_matched_mask, id_score_name):
    signal = reco_taus[reco_matched_mask]
    bkg = reco_taus[~reco_matched_mask]

    sig_scores = ak.to_numpy(
        ak.flatten(getattr(signal, id_score_name))
    )
    bkg_scores = ak.to_numpy(
        ak.flatten(getattr(bkg, id_score_name))
    )

    thresholds = np.unique(
        np.concatenate([sig_scores, bkg_scores])
    )

    eff, mistag = [], []

    for t in thresholds:
        eff.append(np.mean(sig_scores >= t))
        mistag.append(np.mean(bkg_scores >= t))

    roc_auc = auc(mistag, eff)
    return mistag, eff, roc_auc

def tau_id_discrete(reco_taus, reco_matched_mask, wp_fields, labels= None):
    signal = reco_taus[reco_matched_mask]
    bkg = reco_taus[~reco_matched_mask]

    roc_points = []

    for i, wp in enumerate(wp_fields):
        if wp not in reco_taus.fields:
            continue

        sig_pass = ak.to_numpy(ak.flatten(getattr(signal, wp))) == 1
        bkg_pass = ak.to_numpy(ak.flatten(getattr(bkg, wp))) == 1

        eff = np.mean(sig_pass) if len(sig_pass) else 0.0
        mistag = np.mean(bkg_pass) if len(bkg_pass) else 0.0

        label = labels[i] if labels else wp
        roc_points.append((mistag, eff, label))

    return roc_points
    


# --- 4. PLOTTING FUNCTIONS ---







# --- 5. SELECTION CUT FUNCTIONS ---

def apply_custom_offline_cuts(
    reco_taus,
    config
):
    off = config["offline"]

    # --- Extract cuts ---
    pt_cut = off["pt_cut"]
    eta_cut = off["eta_cut"]
    vsjet_name = off["id_vs_jet"]
    vsmu_name = off["id_vs_mu"]
    vse_name = off["id_vs_e"]
    vsjet_cut = off["vs_jet_cut"]
    vsmu_cut = off["vs_mu_cut"]
    vse_cut = off["vs_e_cut"]

    # --- Kinematic masks ---
    pt_mask = reco_taus.pt >= pt_cut
    eta_mask = abs(reco_taus.eta) <= eta_cut
    final_mask = pt_mask & eta_mask


    return reco_taus[final_mask], final_mask


def apply_custom_l1_cuts(
    l1_taus,
    config
):
    l1 = config["l1"]

    pt_cut = l1["pt_cut"]
    eta_cut = l1["eta_cut"]
    loose_nn_name = l1["id_loose_nn"]
    tight_nn_name = l1["id_tight_nn"]
    charge_name = l1["charge"]

    # --- Basic kinematics ---
    pt_mask = l1_taus.pt >= pt_cut
    eta_mask = abs(l1_taus.eta) <= eta_cut
    final_mask = pt_mask & eta_mask



    return l1_taus[final_mask]

def apply_custom_l1ng_cuts(l1_taus, config):
    l1ng = config["l1_ng"]
    pt_cut = config["l1_ng"]["pt_cut"]
    eta_cut = config["l1_ng"]["eta_cut"]

    
    # --- Basic kinematics ---
    pt_mask = l1_taus.pt >= pt_cut
    eta_mask = abs(l1_taus.eta) <= eta_cut

    final_mask = pt_mask & eta_mask

    return l1_taus[final_mask]

def plot_roc_curve(
    *,levels, puppi_wp_config=None, extra_curves=None,
    title="Tau-Tagging ROC Curve Comparison"
):
    plt.figure(figsize=(8, 8))
    metrics = {}

    for lvl in levels:
        label = lvl["label"]
        objects = lvl["objects"]
        mask = lvl["reco_mask"]
        # tagger = lvl["tagger"]
        tagger = lvl.get("tagger", None)
        kind = lvl.get("kind", "continuous")
        


        # if tagger not in objects.fields:
        #     print(f"Skipping {label}: tagger '{tagger}' not found")
        #     continue

        # mistag, eff, auc = tau_id_roc(
        #     objects,
        #     mask,
        #     tagger
        # )

        # plt.plot(
        #     mistag,
        #     eff,
        #     marker="o",
        #     linestyle="-",
        #     label=f"{label} (AUC={auc:.3f})"
        # )

        # metrics[label] = {
        #     "auc": auc,
        #     "mistag": mistag,
        #     "eff": eff
        # }
        if kind == "continuous":
            if tagger not in objects.fields:
                print(f"Skipping {label}: tagger '{tagger}' not found")
                continue

            mistag, eff, roc_auc = tau_id_roc(objects, mask, tagger)

            plt.plot(
                mistag,
                eff,
                #linestyle="-",
                label=f"{label} (AUC={roc_auc:.3f})"
            )

        # ---- Discrete ROC points (L1nnPuppiTau) ----
        elif kind == "discrete":
            roc_points = tau_id_discrete(
                objects,
                mask,
                puppi_wp_config["fields"],
                puppi_wp_config.get("labels")
            )

            for mistag, eff, wp_label in roc_points:
                plt.scatter(
                    mistag,
                    eff,
                    marker="o",
                    s=50,
                    label=f"{label} {wp_label} (mistag: {mistag*100:.2f}%)"
                )
    if extra_curves is not None:
        for curve in extra_curves:
            plt.plot(
                curve["mistag"],
                curve["eff"],
                #linestyle="--",
                linewidth=2,
                label=f'{curve["label"]} (AUC={curve["auc"]:.3f})'
            )


    plt.xlabel("Mistag Rate")
    plt.ylabel("Tau Tagging Efficiency")
    plt.xscale("log")
    plt.ylim(0, 1.05)
    plt.xlim(1e-6, 1.0)
    plt.grid(True, which="both", alpha=0.4)
    plt.legend()
    plt.title(title)
    plt.savefig("ROC Curve Comparison.png")


signal_events = load_and_prepare_data(
    CONFIG["file_pattern"],
    CONFIG["tree_name"],
    collections_to_load=[
        CONFIG["gen"]["collection_name"],
        CONFIG["offline"]["collection_name"],
        CONFIG["l1"]["collection_name"],
        CONFIG["l1_ng"]["collection_name"]
    ],
    max_events=CONFIG["max_events"], correct_pt=False
)

# GEN taus
gen_tau = select_gen_taus(signal_events, from_higgs=True)
gen_tau = gen_tau[(gen_tau.pt > CONFIG["gen"]["pt_cut"]) & (abs(gen_tau.eta) < CONFIG["gen"]["eta_cut"])]

# RECO taus
offline_taus, offline_mask = apply_custom_offline_cuts(signal_events[CONFIG["offline"]["collection_name"]], CONFIG)
l1_taus = apply_custom_l1_cuts(signal_events[CONFIG["l1"]["collection_name"]], CONFIG)
l1ng_taus = apply_custom_l1ng_cuts(signal_events[CONFIG["l1_ng"]["collection_name"]], CONFIG)

# Match gen → reco
gen_matched_off, reco_matched_off = match_gen_to_reco(gen_tau, offline_taus, CONFIG["matching_cone_size"])
gen_matched_l1, reco_matched_l1 = match_gen_to_reco(gen_tau, l1_taus, CONFIG["matching_cone_size"])
gen_matched_l1ng, reco_matched_l1ng = match_gen_to_reco(gen_tau, l1ng_taus, CONFIG["matching_cone_size"])

# ----------------------------
# 3. LOAD QCD BACKGROUND (HPC-friendly)
# ----------------------------
qcd_paths = glob.glob("/rds/general/user/al3622/home/tau-analysis/tau-analysis/clustering_data/QCD_Pt-*/*.root")

qcd_l1_list = []
qcd_l1ng_list = []

for path in qcd_paths:
    events = load_and_prepare_data(
        path,
        CONFIG["tree_name"],
        collections_to_load=[CONFIG["l1"]["collection_name"], CONFIG["l1_ng"]["collection_name"]],
        max_events=None, correct_pt=False
    )
    qcd_l1_list.append(apply_custom_l1_cuts(events[CONFIG["l1"]["collection_name"]], CONFIG))
    qcd_l1ng_list.append(apply_custom_l1ng_cuts(events[CONFIG["l1_ng"]["collection_name"]], CONFIG))

qcd_l1 = ak.concatenate(qcd_l1_list, axis=0)
qcd_l1ng = ak.concatenate(qcd_l1ng_list, axis=0)

# Background masks (all False)
qcd_l1_mask = ak.zeros_like(qcd_l1.pt, dtype=bool)
qcd_l1ng_mask = ak.zeros_like(qcd_l1ng.pt, dtype=bool)

# ----------------------------
# 4. BUILD ROC LEVELS
# ----------------------------
roc_levels = [
    {
        "label": "Offline",
        "objects": offline_taus,
        "reco_mask": reco_matched_off,  # signal = matched taus
        "tagger": CONFIG["offline"]["tagger_name"],
        "kind": "continuous"
    },
    {
        "label": "L1 PUPPI Taus",
        "objects": ak.concatenate([l1_taus, qcd_l1], axis=0),
        "reco_mask": ak.concatenate([reco_matched_l1, qcd_l1_mask], axis=0),
        "kind": "discrete"
    },
    {
        "label": "L1 NG Taus",
        "objects": ak.concatenate([l1ng_taus, qcd_l1ng], axis=0),
        "reco_mask": ak.concatenate([reco_matched_l1ng, qcd_l1ng_mask], axis=0),
        "tagger": CONFIG["l1_ng"]["tagger_name"],
        "kind": "continuous"
    }
]
metrics = {}
puppi_wp_config = {
"fields": [
    "passLooseNN",
    "passTightNN",
    "passLooseNNMass",
    "passTightNNMass",
],
"labels": [
    "Loose NN",
    "Tight NN",
    "Loose NN+Mass",
    "Tight NN+Mass",
],}
part_roc = np.load("qcd_roc_pf_val.npz")
partroc_puppi = np.load("qcd_roc_weighted_val.npz")

part_fpr = part_roc["fpr"]
part_tpr = part_roc["tpr"]
part_auc = part_roc["auc"]
partfpr_puppi = partroc_puppi["fpr"]
parttpr_puppi = partroc_puppi["tpr"]
partauc_puppi = partroc_puppi["auc"]


roc_metrics = plot_roc_curve(
levels=roc_levels,
puppi_wp_config=puppi_wp_config,
extra_curves=[
    {
        "label": "Particle Transformer PF",
        "mistag": part_fpr,
        "eff": part_tpr,
        "auc": part_auc
    },    
    {
        "label": "Particle Transformer PUPPI",
        "mistag": partfpr_puppi,
        "eff": parttpr_puppi,
        "auc": partauc_puppi
    }
])

metrics["roc"] = roc_metrics

