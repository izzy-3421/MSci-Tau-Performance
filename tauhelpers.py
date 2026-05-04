import json
import uproot 
import awkward as ak 
import vector 
import numpy as np 
import matplotlib.pyplot as plt 
import matplotlib.colors as colors 
from sklearn.metrics import auc 
import warnings
from scipy.optimize import linear_sum_assignment
import os
import torch

def load_and_prepare_data(file_pattern, tree_name, collections_to_load, max_events, correct_pt = True, CONFIG=None):
    print(f"Loading data from {file_pattern}...")
    if CONFIG is None:
        with open("Higgstau.json", "r") as config_file:
            CONFIG = json.load(config_file)

    # try:
    #     events = uproot.concatenate(
    #         f"{file_pattern}:{tree_name}", library="ak", entry_stop=max_events
    #     )
    # except FileNotFoundError:
    #     print(
    #         f"Error: No files found matching '{file_pattern}'. Please update the path."
    #     )
    #     exit()
    
    # branches_to_load = []

    # for prefix in collections_to_load:
    #     # load all branches with this prefix
    #     branches_to_load.append(f"{prefix}_*")

    # # If GenPart is requested
    # if "GenPart" in collections_to_load:
    #     branches_to_load.append("GenPart_*")

    # print("Branches requested:")
    # for b in branches_to_load:
    #     print("   ", b)

    # # ------------------------------------------------------------
    # # 2️⃣ Load only requested branches
    # # ------------------------------------------------------------
    # try:
    #     events = uproot.concatenate(
    #         f"{file_pattern}:{tree_name}",
    #         filter_name=branches_to_load,
    #         library="ak",
    #         entry_stop=max_events,
    #     )
    # except FileNotFoundError:
    #     print(f"Error: No files found matching '{file_pattern}'.")
    #     exit()


    # print("Reshaping data into nested objects...")
    # for prefix in collections_to_load:
    #     prefixed_fields = [
    #         field for field in events.fields if field.startswith(prefix + "_")
    #     ]
    #     if not prefixed_fields:
    #         print(f"Warning: No fields found with prefix '{prefix}_'. Skipping.")
    #         continue
    #     field_map = {
    #         field.replace(prefix + "_", ""): events[field] for field in prefixed_fields
    #     }
    #     events[prefix] = ak.zip(field_map)

    # print("Creating 4-vector objects...")
    # for prefix in collections_to_load:
    #     if prefix in events.fields and "pt" in events[prefix].fields:

    #         # Default to using the raw pt
    #         pt_field = events[prefix].pt

    #         # Handle mass:
    #         if "mass" in events[prefix].fields:
    #             mass_field = events[prefix].mass
    #         elif "et" in events[prefix].fields:
    #             # Calculate L1 mass from et, pt, and eta
    #             m2 = (events[prefix].et ** 2 - events[prefix].pt ** 2) * (
    #                 np.cosh(events[prefix].eta) ** 2
    #             )
    #             m2_positive = ak.where(m2 < 0, 0, m2)
    #             mass_field = np.sqrt(m2_positive)
    #         else:
    #             mass_field = ak.zeros_like(pt_field)

    #         # Apply pT Corrections if this is the offline jet
    #         if correct_pt:
    #             if prefix == CONFIG["offline"]["collection_name"]:
    #                 tagger_name = CONFIG["offline"]["tagger_name"]
    #                 print(
    #                     f"Applying pT regression corrections to {prefix} {tagger_name}..."
    #                 )
    #                 if tagger_name.startswith("btagPNet"):
    #                     pt_corrected = (
    #                         events[prefix].pt
    #                         * events[prefix].PNetRegPtRawCorr
    #                         * events[prefix].PNetRegPtRawCorrNeutrino
    #                     )
    #                 elif tagger_name.startswith("btagUParTAK4"):
    #                     pt_corrected = (
    #                         events[prefix].pt
    #                         * events[prefix].UParTAK4RegPtRawCorr
    #                         * events[prefix].UParTAK4RegPtRawCorrNeutrino
    #                     )
    #                 else:
    #                     pt_corrected = events[
    #                         prefix
    #                     ].pt  # No correction if unknown tagger

    #                 pt_corrected = (
    #                     events[prefix].pt
    #                     * events[prefix].PNetRegPtRawCorr
    #                     * events[prefix].PNetRegPtRawCorrNeutrino
    #                 )
    #                 # Scale mass by the same correction factor
    #                 correction_factor = ak.where(
    #                     events[prefix].pt > 0, pt_corrected / events[prefix].pt, 1.0
    #                 )
    #                 mass_field = mass_field * correction_factor
    #                 pt_field = pt_corrected

    #             elif (
    #                 prefix == CONFIG["l1_ng"]["collection_name"]
    #                 and "ptCorrection" in events[prefix].fields
    #             ):
    #                 pt_corrected = events[prefix].pt * events[prefix].ptCorrection
    #                 correction_factor = ak.where(
    #                     events[prefix].pt > 0, pt_corrected / events[prefix].pt, 1.0
    #                 )
    #                 mass_field = mass_field * correction_factor
    #                 pt_field = pt_corrected

    #         # getting the softmaxed scores for the next gen L1 jets
    #         if prefix == CONFIG["l1_ng"]["collection_name"] and CONFIG["l1_ng"][
    #             "collection_name"
    #         ].endswith("NG"):
    #             l1_tag_scores = {
    #                 field: events[prefix][field]
    #                 for field in events[prefix].fields
    #                 if field.endswith("Score")
    #             }
    #             for score in l1_tag_scores.keys():
    #                 events[prefix, score] = l1_tag_scores[score]

    #             b_v_udscg_score = events[prefix]["bTagScore"] / (
    #                 events[prefix]["bTagScore"]
    #                 + events[prefix]["cTagScore"]
    #                 + events[prefix]["udsTagScore"]
    #                 + events[prefix]["gTagScore"]
    #             )
    #             c_v_b_score = events[prefix]["cTagScore"] / (
    #                 events[prefix]["cTagScore"] + events[prefix]["bTagScore"]
    #             )

    #             events[prefix, "b_v_udscg_score"] = b_v_udscg_score
    #             events[prefix, "c_v_b_score"] = c_v_b_score

    #         events[prefix, "vector"] = ak.zip(
    #             {
    #                 "pt": pt_field,
    #                 "eta": events[prefix].eta,
    #                 "phi": events[prefix].phi,
    #                 "mass": mass_field,
    #             },
    #             with_name="Momentum4D",
    #         )
    #         et_field = np.sqrt(pt_field**2 + mass_field**2) * np.cosh(
    #             events[prefix].eta
    #         )
    #         events[prefix, "et"] = et_field

    #         e_field = np.sqrt(
    #             (pt_field * np.cosh(events[prefix].eta)) ** 2 + mass_field**2
    #         )
    #         events[prefix, "e"] = e_field

    # print(f"Loaded and restructured {len(events)} events.")
    # return events
    
    """
    Loads the ROOT file, restructures the flat branches into objects,
    and creates 4-vector representations.
    """
    print(f"Loading data from {file_pattern}...")

    try:
        events = uproot.concatenate(
            f"{file_pattern}:{tree_name}",
            library="ak",
            entry_stop=max_events
        )
    except FileNotFoundError:
        print(
            f"Error: No files found matching '{file_pattern}'. "
            "Please update the path."
        )
        exit()

    print("Reshaping data into nested objects...")

    for prefix in collections_to_load:
        if prefix == "GenTau":
            gen_fields = [
                f for f in events.fields if f.startswith("GenPart_")
            ]
            if not gen_fields:
                print("Warning: No GenPart fields found. Skipping GenTau.")
                continue

            field_map = {
                f.replace("GenPart_", ""): events[f]
                for f in gen_fields
            }
            events[prefix] = ak.zip(field_map)
            continue

        # --- Standard prefix-based restructuring ---
        prefixed_fields = [
            f for f in events.fields if f.startswith(prefix + "_")
        ]
        if not prefixed_fields:
            print(
                f"Warning: No fields found with prefix '{prefix}_'. Skipping."
            )
            continue

        field_map = {
            f.replace(prefix + "_", ""): events[f]
            for f in prefixed_fields
        }
        events[prefix] = ak.zip(field_map)

    print("Creating 4-vector objects...")

    for prefix in collections_to_load:
        if prefix not in events.fields:
            continue

        obj = events[prefix]
        if "pt" not in obj.fields or "eta" not in obj.fields:
            continue

        # --- pt ---
        pt_field = obj.pt

        # --- mass ---
        if "mass" in obj.fields:
            mass_field = obj.mass
        else:
            mass_field = ak.zeros_like(pt_field)

        # --- Tau pt corrections ---
        if prefix == "Tau":
            if "ptCorrPNet" in obj.fields:
                correction = ak.where(obj.pt > 0, obj.ptCorrPNet, 1.0)
                pt_field = pt_field * correction
                mass_field = mass_field * correction
            elif "ptCorrUParT" in obj.fields:
                correction = ak.where(obj.pt > 0, obj.ptCorrUParT, 1.0)
                pt_field = pt_field * correction
                mass_field = mass_field * correction

        # --- Build 4-vector ---
        events[prefix, "vector"] = ak.zip(
            {
                "pt": pt_field,
                "eta": obj.eta,
                "phi": obj.phi,
                "mass": mass_field,
            },
            with_name="Momentum4D",
        )

        # --- ET ---
        et_field = np.sqrt(pt_field**2 + mass_field**2) * np.cosh(obj.eta)
        events[prefix, "et"] = et_field

    print(f"Loaded and restructured {len(events)} events.")
    return events


def select_gen_taus(events, from_higgs=False):
    gen = events.GenPart
    is_tau = abs(gen.pdgId) == 15

    if "isHadronicTau" in gen.fields:
        is_had_tau = gen.isHadronicTau == True
    else:
        raise RuntimeError("isHadronicTau not found")

    if from_higgs:
        is_higgs = gen.pdgId == 25
        higgs_idx = ak.local_index(gen)[is_higgs]
        mother_idx = gen.genPartIdxMother[:, :, None]
        is_from_h = ak.any(
            mother_idx == higgs_idx[:, None, :],
            axis=2
        )
        mask = is_tau & is_had_tau & is_from_h
    else:
        mask = is_tau & is_had_tau

    return gen[mask]

def select_gen_Higgs(events):
    is_higgs = events.GenPart.pdgId == 25
    print(f"Found {ak.sum(ak.num(events.GenPart[is_higgs]))} Higgs bosons.")
    return events.GenPart[is_higgs]

def apply_custom_cuts(reco_taus,
    config,
    key="offline",
    kinematic_only=False,
    return_taus=True):
    subcfg = config[key]

    pt_cut = subcfg["pt_cut"]
    eta_cut = subcfg["eta_cut"]

    print(f"\nApplying custom pT cut of {pt_cut} GeV for taus...")
    pt_mask = reco_taus.pt > pt_cut
    eta_mask = abs(reco_taus.eta) < eta_cut
    final_mask = pt_mask & eta_mask

    if not kinematic_only:
        print("Applying tau ID cuts...")

        # Tau ID working points (usually integers: 0–7)
        vsjet_cut = subcfg["vsjet_cut"]
        vse_cut = subcfg["vse_cut"]
        vsmu_cut = subcfg["vsmu_cut"]

        tau_id = subcfg["tau_id_name"]  # e.g. "idDeepTau2017v2p1"

        vsjet_mask = getattr(reco_taus, f"{tau_id}VSjet") >= vsjet_cut
        vse_mask = getattr(reco_taus, f"{tau_id}VSe") >= vse_cut
        vsmu_mask = getattr(reco_taus, f"{tau_id}VSmu") >= vsmu_cut

        final_mask = final_mask & vsjet_mask & vse_mask & vsmu_mask

        # Optional: decay mode selection (common for τh)
        if "decay_modes" in subcfg:
            dm_mask = ak.any(
                reco_taus.decayMode[:, None]
                == np.array(subcfg["decay_modes"]),
                axis=1,
            )
            final_mask = final_mask & dm_mask

    if not return_taus:
        return final_mask
    else:
        return reco_taus[final_mask]
    
def one_hot_encode_l1_puppi(flat_ids, n_classes=5):
    """One-hot encodes class labels present in the L1 Puppi collection

    Args:
        flat_ids (_type_): Assuming ids are in the range [0, n_classes-1].
                            Shape of flat_ids: [n_jets, n_constituents]
        n_classes (int, optional): Number of classes for one-hot encoding. Defaults to 5.

    Returns:
        one_hot: One-hot encoded array of shape [n_jets, n_constituents, n_classes]
    """
    one_hot = np.zeros(
        (flat_ids.shape[0], flat_ids.shape[1], n_classes), dtype=np.float32
    )
    for i in range(n_classes):
        one_hot[..., i] = (flat_ids == i).astype(np.float32)
    return one_hot


def one_hot_decode(one_hot_ids):
    return np.argmax(one_hot_ids, axis=-1)

def get_efficiency_mask(gen_particles, reco_objects, CONFIG=None):
    """Returns a boolean mask for gen_particles, True if matched."""

    if CONFIG is None:
        with open("Higgstau.json", "r") as config_file:
            CONFIG = json.load(config_file)
    
    gen_expanded = gen_particles.vector[:, :, None]
    reco_expanded = reco_objects.vector[:, None, :]
    delta_r_matrix = gen_expanded.deltaR(reco_expanded)
    min_delta_r = ak.min(delta_r_matrix, axis=2)
    is_matched = min_delta_r < CONFIG["matching_cone_size"]
    return ak.fill_none(is_matched, False)

def get_purity_mask(gen_particles, reco_objects, CONFIG=None):
    """Returns a boolean mask for reco_objects, True if matched."""
    if CONFIG is None:
        with open("Higgstau.json", "r") as config_file:
            CONFIG = json.load(config_file)
    gen_expanded = gen_particles.vector[:, None, :]
    reco_expanded = reco_objects.vector[:, :, None]
    delta_r_matrix = reco_expanded.deltaR(gen_expanded)
    min_delta_r = ak.min(delta_r_matrix, axis=2)
    is_matched = min_delta_r < CONFIG["matching_cone_size"]
    return ak.fill_none(is_matched, False)

def get_efficiency_mask_hungarian(gen_particles, reco_objects, CONFIG=None):
    """
    Matches using Hungarian Algorithm (1-to-1 uniqueness).
    Returns a boolean mask for gen_particles.
    """
    if CONFIG is None:
        with open("Higgstau.json", "r") as config_file:
            CONFIG = json.load(config_file)

    is_matched_list = []
    for i in range(len(gen_particles)):
        gen_vec = gen_particles[i].vector
        reco_vec = reco_objects[i].vector
        
        if len(gen_vec) == 0 or len(reco_vec) == 0:
            is_matched_list.append(np.zeros(len(gen_vec), dtype=bool))
            continue
            
        # Shape: (N_gen, N_reco)
        # Note: vector library deltaR expects (N, 1) vs (1, M) broadcasting
        matrix = reco_vec[:, None].deltaR(gen_vec[None, :])
        
        # row_ind are indices in Reco, col_ind are indices in Gen
        row_ind, col_ind = linear_sum_assignment(matrix)
        
        valid_matches = matrix[row_ind, col_ind] < CONFIG["matching_cone_size"]
        event_mask = np.zeros(len(gen_vec), dtype=bool)
        
        # Set True only for gen indices that were assigned AND within cone
        event_mask[col_ind[valid_matches]] = True
        
        is_matched_list.append(event_mask)
        
    return ak.Array(is_matched_list)

def get_purity_mask_hungarian(gen_particles, reco_objects, CONFIG=None):
    """
    Matches using Hungarian Algorithm (1-to-1 uniqueness).
    Returns a boolean mask for reco_objects.
    """
    if CONFIG is None:
        with open("Higgstau.json", "r") as config_file:
            CONFIG = json.load(config_file)

    is_matched_list = []
    for i in range(len(gen_particles)):
        gen_vec = gen_particles[i].vector
        reco_vec = reco_objects[i].vector
        
        if len(gen_vec) == 0 or len(reco_vec) == 0:
            is_matched_list.append(np.zeros(len(reco_vec), dtype=bool))
            continue
            
        # Shape: (N_reco, N_gen)
        # Note: vector library deltaR expects (N, 1) vs (1, M) broadcasting
        matrix = reco_vec[:, None].deltaR(gen_vec[None, :])
        
        # row_ind are indices in Reco, col_ind are indices in Gen
        row_ind, col_ind = linear_sum_assignment(matrix)
        
        valid_matches = matrix[row_ind, col_ind] < CONFIG["matching_cone_size"]
        event_mask = np.zeros(len(reco_vec), dtype=bool)
        
        # Set True only for reco indices that were assigned AND within cone
        event_mask[row_ind[valid_matches]] = True
        
        is_matched_list.append(event_mask)
        
    return ak.Array(is_matched_list)

def calculate_pur_eff_vs_variable(gen_particles, reco_objects, mask, variable, bins, is_purity_plot=False):
    """
    Calculates purity or efficiency vs. a kinematic variable for given reconstructed objects.
    Purity is defined as the fraction of reconstructed objects that are matched to a generated particle.
    Efficiency is defined as the fraction of generated particles that are matched to a reconstructed object.
    Returns the fraction and the error for each bin. The error is calculated using the Ullrich and Xu method.
    """

    if is_purity_plot:
        all_var = ak.to_numpy(ak.flatten(getattr(reco_objects, variable)))
        matched_var = ak.to_numpy(ak.flatten(getattr(reco_objects[mask], variable)))
    else:
        all_var = ak.to_numpy(ak.flatten(getattr(gen_particles, variable)))
        matched_var = ak.to_numpy(ak.flatten(getattr(gen_particles[mask], variable)))
    
    h_total, _ = np.histogram(all_var, bins=bins)
    h_matched, _ = np.histogram(matched_var, bins=bins)
    
    frac_offline = np.divide(h_matched, h_total, out=np.zeros_like(h_total, dtype=float), where=h_total!=0)
    err_offline = np.sqrt(((h_matched + 1) * (h_total - h_matched + 1)) / ((h_total + 2)**2 * (h_total + 3)))  # Ullrich and Xu

    return frac_offline, err_offline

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

def get_pure_jet_idxs_cross_matched(gen_particles, reco_objects, CONFIG=None):
    """
    Returns the indices of the matched reco_objects for each gen_particle using cross-matching.
    
    gen_particles: generated b-jets
    reco_objects: reconstructed b-jets
    CONFIG: Configuration dictionary
    """
    if CONFIG is None:
        with open("Higgstau.json", "r") as config_file:
            CONFIG = json.load(config_file)
    
    gen_vec = gen_particles.vector[:, :, None]
    reco_vec = reco_objects.vector[:, None, :]
    
    delta_r_matrix = gen_vec.deltaR(reco_vec)
    # shape: (events, n_gen)
    idx_closest_reco_to_gen = ak.argmin(delta_r_matrix, axis=2)
    # shape: (events, n_reco)
    idx_closest_gen_to_reco = ak.argmin(delta_r_matrix, axis=1)
    # Get the index of the Gen particle that the closest Reco jet points to
    back_check_idx = idx_closest_gen_to_reco[idx_closest_reco_to_gen]
    # Create indices for comparison (0, 1, 2...)
    gen_indices = ak.local_index(gen_particles, axis=1)
    min_dr_values = ak.min(delta_r_matrix, axis=2)
    is_mutual_match = (
        (back_check_idx == gen_indices) & 
        (min_dr_values < CONFIG["matching_cone_size"])
    )
    
    matched_reco_indices = idx_closest_reco_to_gen[is_mutual_match]
    
    return matched_reco_indices

def get_purity_mask_cross_matched(gen_particles, reco_objects, CONFIG=None):

    if CONFIG is None:
        with open("Higgstau.json", "r") as config_file:
            CONFIG = json.load(config_file)
    
    dr_matrix_reco_major = reco_objects[:, :, None].vector.deltaR(gen_particles[:, None, :].vector)
    # Find closest GEN quark for each RECO jet. Values are Gen Indices (or None if N_gen=0)
    idx_closest_gen_for_reco = ak.argmin(dr_matrix_reco_major, axis=2) # events, n_reco
    min_dr_reco_major = ak.fill_none(ak.min(dr_matrix_reco_major, axis=2), np.inf) # events, n_reco

    dr_matrix_gen_major = gen_particles[:, :, None].vector.deltaR(reco_objects[:, None, :].vector)
    # Find closest RECO jet for each GEN quark. Values are Reco Indices
    idx_closest_reco_for_gen = ak.argmin(dr_matrix_gen_major, axis=2) # events, n_gen

    # We are indexing (Events, N_gen) using indices of shape (Events, N_reco)
    # If idx_closest_gen_for_reco is None (no Gen quarks), this returns None safely.
    back_check_reco_idx = idx_closest_reco_for_gen[idx_closest_gen_for_reco]

    reco_idxs = ak.local_index(reco_objects, axis=1)
    # fill_none(-1) handles the cases where N_gen=0 (where back_check is None)
    # so they don't crash the comparison against integer Reco IDs.
    pure_cross_matched = (
        (ak.fill_none(back_check_reco_idx, -1) == reco_idxs) & 
        (min_dr_reco_major < CONFIG["matching_cone_size"])
    )
    
    return pure_cross_matched

def extract_wandb_run_id(run_path):
    return run_path[run_path.rfind("/") + 1 :]


def get_wandb_save_path(run_id, wandb_dir=None):
    wandb_dir = os.path.join(os.getcwd(), "wandb") if wandb_dir is None else wandb_dir
    run_dirs = os.listdir(os.path.join(os.getcwd(), "wandb"))
    run_dir_needed = ""
    for run_dir in run_dirs:
        if run_dir.endswith(run_id):
            run_dir_needed = run_dir
            break
    run_dir_path = os.path.join(wandb_dir, run_dir_needed)
    return run_dir_path


def get_model_ckpt(run_id, ckpt_name="best_part_model.pth", wandb_dir="wandb"):
    run_dir_path = get_wandb_save_path(run_id, wandb_dir=wandb_dir)
    ckpt_path = os.path.join(run_dir_path, "files", ckpt_name)
    ckpt = torch.load(ckpt_path, weights_only=True)
    return ckpt
