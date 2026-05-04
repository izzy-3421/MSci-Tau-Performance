import os
import json
import numpy as np
import awkward as ak
import vector
import fastjet
import argparse
import glob

from tqdm import tqdm

from tauhelpers import (load_and_prepare_data,
    select_gen_taus,
    apply_custom_cuts,
    one_hot_encode_l1_puppi,
    select_gen_Higgs, get_purity_mask_cross_matched)

ak.behavior.update(vector.backends.awkward.behavior)

def compute_kinematic_weights(pt, eta, y, n_bins_pt=100, n_bins_eta=50, max_pt=300, clip_max=10.0, on_signal=True):
    # Use fixed ranges to ensure stability.
    pt_bins = np.linspace(0, max_pt, n_bins_pt + 1)
    eta_bins = np.linspace(-2.3, 2.3, n_bins_eta + 1)

    # 2. Split Data
    sig_mask = y == 1
    bkg_mask = y == 0

    pt_sig, eta_sig = pt[sig_mask], eta[sig_mask]
    pt_bkg, eta_bkg = pt[bkg_mask], eta[bkg_mask]

    # 3. Compute 2D Histograms (Probability Densities)
    # density=True normalizes sum of integrals to 1
    # Adding a tiny epsilon (1e-10) prevents division by zero
    H_sig, _, _ = np.histogram2d(
        pt_sig, eta_sig, bins=[pt_bins, eta_bins], density=True
    )
    H_bkg, _, _ = np.histogram2d(
        pt_bkg, eta_bkg, bins=[pt_bins, eta_bins], density=True
    )

    H_sig = np.maximum(H_sig, 1e-10)
    H_bkg = np.maximum(H_bkg, 1e-10)

    # 4. Calculate Ratio Map: P(B) / P(S)
    # This is the weight we need to apply to Signal to make it look like Bkg
    if on_signal:
        ratio_map = np.divide(H_bkg, H_sig)
    else:
        ratio_map = np.divide(H_sig, H_bkg)

    # 5. Map Weights back to individual events
    # Find which bin each event falls into
    # We clip indices to ensure they stay within the histogram bounds
    pt_idx = np.searchsorted(pt_bins, pt) - 1
    eta_idx = np.searchsorted(eta_bins, eta) - 1

    pt_idx = np.clip(pt_idx, 0, n_bins_pt - 1)
    eta_idx = np.clip(eta_idx, 0, n_bins_eta - 1)

    # Lookup weights for all events
    all_weights = ratio_map[pt_idx, eta_idx]

    # 6. Apply Logic: Only reweight Signal or Background based on on_signal flag
    # If on_signal=True
    # If y=0 (Bkg), weight = 1.0
    # If y=1 (Sig), weight = Ratio
    # If on_signal=False, reverse
    final_weights = np.ones_like(y, dtype=np.float32)
    if on_signal:
        final_weights[sig_mask] = all_weights[sig_mask]
    else:
        final_weights[bkg_mask] = all_weights[bkg_mask]
    # 7. Clip Weights
    # If P(S) is very small in some bin, the weight becomes huge.
    # This destabilises training. Clipping (e.g., at 10) is standard practice.
    final_weights = np.clip(final_weights, 0.1, clip_max)

    if not on_signal:
        print(f"Weight Statistics (Background only):")
        print(f"  Mean: {np.mean(final_weights[bkg_mask]):.3f}")
        print(f"  Max:  {np.max(final_weights[bkg_mask]):.3f}")
    else:
        print(f"Weight Statistics (Signal only):")
        print(f"  Mean: {np.mean(final_weights[sig_mask]):.3f}")
        print(f"  Max:  {np.max(final_weights[sig_mask]):.3f}")

    return final_weights

def cluster_candidates(events, config, key, dist_param=0.4):
    collection_name = config[key]["collection_name"]
    candidates = events[collection_name]

    # Apply tau-specific candidate cuts
    candidates = apply_custom_cuts(
        candidates,
        config,
        key,
        kinematic_only=True,
    )

    # 2. Prepare FastJet inputs with user_index
    fj_inputs = ak.zip(
        {
            "px": candidates.vector.px,
            "py": candidates.vector.py,
            "pz": candidates.vector.pz,
            "E": candidates.vector.e,
            "user_index": ak.local_index(candidates, axis=1),
        },
        with_name="Momentum4D",
    )

    # 3. Cluster with small R
    jet_def = fastjet.JetDefinition(
        fastjet.antikt_algorithm,
        dist_param,
    )
    cluster = fastjet.ClusterSequence(fj_inputs, jet_def)

    # 4. Jet-level pT cut
    min_jet_pt = config[key].get("tau_jet_pt_cut", 20.0)
    jets = cluster.inclusive_jets(min_pt=min_jet_pt) 

    # 5. Constituents with indices
    constituents = cluster.constituents(min_pt=min_jet_pt)
    constituent_indices = constituents.user_index

    # 6. Recover full candidate objects
    n_constituents_per_jet = ak.num(constituent_indices, axis=2)
    n_jets_per_event = ak.num(constituent_indices, axis=1)

    flat_indices = ak.flatten(constituent_indices, axis=2)
    flat_recovered = candidates[flat_indices]

    flat_counts = ak.flatten(n_constituents_per_jet)
    all_constituents = ak.flatten(flat_recovered, axis=1)

    jets_constituents = ak.unflatten(all_constituents, flat_counts, axis=0)
    recovered_constituents = ak.unflatten(
        jets_constituents, n_jets_per_event, axis=0
    )

    # 7. Build jet objects
    jet_vectors = ak.zip(
        {
            "pt": jets.pt,
            "eta": jets.eta,
            "phi": jets.phi,
            "mass": jets.mass,
        },
        with_name="Momentum4D",
    )

    jets_base = ak.zip(
        {
            "pt": jets.pt,
            "eta": jets.eta,
            "phi": jets.phi,
            "mass": jets.mass,
            "vector": jet_vectors,
        }
    )

    jets_with_constituents = ak.with_field(
        jets_base,
        recovered_constituents,
        "constituents",
    )

    return jets_with_constituents

def gen_tau_to_jets(gen_tau, l1_jets, dr_max=0.3):
    """
    Returns matched gen tau per jet.
    Output shape matches l1_jets structure.
    Unmatched jets -> None
    """
    jet_vec = l1_jets.vector[:, :, None]
    gen_vec = gen_tau.vector[:, None, :]

    dr = jet_vec.deltaR(gen_vec)
    min_dr = ak.min(dr, axis=2)
    best_match_idx = ak.argmin(dr, axis=2)

    matched = gen_tau[best_match_idx]

    # Mask unmatched
    matched = ak.mask(matched, min_dr < dr_max)

    return matched

def process_batch(config,
    collections_to_load=None,
    n_constituents=16,              # [TAU CHANGE] taus have fewer constituents
    min_constituents=1,
    collection_key="l1_pf",
    cluster_using_fastjet=True,
    cluster_dist_param=0.4):
    file_pattern = config["file_pattern"]
    tree_name = config["tree_name"]
    max_events = config["max_events"]

    if collections_to_load is None:
        collections_to_load = [
            config[collection_key]["collection_name"],
            config["l1_ng"]["collection_name"],
            "GenPart",
        ]

    # ------------------------------------------------------------
    # Load events
    # ------------------------------------------------------------
    events = load_and_prepare_data(
        file_pattern,
        tree_name,
        collections_to_load,
        max_events=max_events,
        correct_pt=False,
        CONFIG=config,
    )

    # ------------------------------------------------------------
    # [TAU CHANGE] GEN-LEVEL LABEL DEFINITION
    # ------------------------------------------------------------
    # Select *hadronic* taus only (exclude leptonic decays)
    gen_tau = select_gen_taus(events)

    n_gen_tau_before = ak.sum(ak.num(gen_tau, axis=1))
    gen_tau = apply_custom_cuts(gen_tau, config, "gen", kinematic_only=True)
    n_gen_tau_after = ak.sum(ak.num(gen_tau, axis=1))

    print(
        f"  Gen hadronic taus: {n_gen_tau_before} -> {n_gen_tau_after} after pT/eta cuts"
    )

    # ------------------------------------------------------------
    # Jet clustering (unchanged infrastructure)
    # ------------------------------------------------------------
    if cluster_using_fastjet:
        print(f"Clustering {collection_key} (tau jets)...")

        clustered_jets = cluster_candidates(
            events,
            config,
            collection_key,
            dist_param=cluster_dist_param,
        )
        jet_pt_cut = config[collection_key]["jet_pt_cut"]
        clustered_jets = clustered_jets[clustered_jets.pt > jet_pt_cut]


        # n_clustered = ak.sum(ak.num(clustered_jets, axis=1))
        # print(f"  Clustered jets: {n_clustered}")

        # # Sort jets by pT
        # sorted_idx = ak.argsort(clustered_jets.pt, axis=1, ascending=False)
        # l1_jets = clustered_jets[sorted_idx]

        # # Constituents already recovered
        # matched_cands = l1_jets.constituents

        # # Sort constituents by pT (ParT convention)
        # const_sort = ak.argsort(matched_cands.pt, axis=2, ascending=False)
        # matched_cands = matched_cands[const_sort]
        l1_jets = clustered_jets[ak.argsort(clustered_jets.pt, axis=1, ascending=False)]

        # Explicitly assign PF candidates from BarrelExtPuppi as constituents
        l1_puppi = events[config["l1_pf"]["collection_name"]]
        l1_puppi = apply_custom_cuts(l1_puppi, config, "l1_pf", kinematic_only=True)

        # Delta-R match to reference jets
        l1_jet_vecs = l1_jets.vector[:, :, None]
        l1_cand_vec = l1_puppi.vector[:, None, :]
        in_cone = l1_jet_vecs.deltaR(l1_cand_vec) < 0.4
        cands_bc, mask_bc = ak.broadcast_arrays(l1_puppi[:, None, :], in_cone)
        matched_cands = cands_bc[mask_bc]

        # Sort by pT
        const_sort = ak.argsort(matched_cands.pt, axis=2, ascending=False)
        matched_cands = matched_cands[const_sort]

    else:
        # --------------------------------------------------------
        # Fallback: ΔR-based matching (unchanged logic)
        # --------------------------------------------------------
        l1_col = config["l1_ng"]["collection_name"]
        l1_puppi_col = config["l1_pf"]["collection_name"] 

        l1_jets = events[l1_col]
        l1_jets = apply_custom_cuts(l1_jets, config, "l1_ng", kinematic_only=True)
        l1_jets = l1_jets[ak.argsort(l1_jets.pt, axis=1, ascending=False)]

        l1_puppi = events[l1_puppi_col]
        l1_puppi = apply_custom_cuts(
            l1_puppi, config, "l1_pf", kinematic_only=True
        )

        l1_jet_vecs = l1_jets.vector[:, :, None]
        l1_cand_vec = l1_puppi.vector[:, None, :]

        # [TAU CHANGE] tighter cone often used
        in_cone = l1_jet_vecs.deltaR(l1_cand_vec) < 0.4

        cands_bc, mask_bc = ak.broadcast_arrays(l1_puppi[:, None, :], in_cone)
        matched_cands = cands_bc[mask_bc]

        const_sort = ak.argsort(matched_cands.pt, axis=2, ascending=False)
        matched_cands = matched_cands[const_sort]

    # ------------------------------------------------------------
    # Jet-level kinematics
    # ------------------------------------------------------------
    j_pt  = l1_jets.pt[:, :, None]
    j_eta = l1_jets.eta[:, :, None]
    j_phi = l1_jets.phi[:, :, None]

    # ------------------------------------------------------------
    # Constituent-level features (unchanged – tau-friendly!)
    # ------------------------------------------------------------
    vec = matched_cands.vector
    m_pt   = vec.pt
    m_eta  = vec.eta
    m_phi  = vec.phi
    m_mass = vec.mass

    m_dxy    = matched_cands.dxy
    m_z0     = matched_cands.z0
    m_charge = matched_cands.charge
    m_w      = matched_cands.puppiWeight
    m_id     = matched_cands.id

    log_pt_rel = np.log(np.maximum(m_pt, 1e-3) / np.maximum(j_pt, 1e-3))

    deta = m_eta - j_eta
    dphi = (m_phi - j_phi + np.pi) % (2 * np.pi) - np.pi

    log_dr = np.log(np.maximum(np.sqrt(deta**2 + dphi**2), 1e-3))

    # ------------------------------------------------------------
    # Padding helpers
    # ------------------------------------------------------------
    def pad_and_fill(arr, target=n_constituents):
        return ak.fill_none(ak.pad_none(arr, target, axis=2, clip=True), 0.0)

    feature_list = [
        pad_and_fill(m_pt),        # 0: pt
        pad_and_fill(m_eta),       # 1: eta
        pad_and_fill(m_phi),       # 2: phi
        pad_and_fill(m_charge),    # 3: charge

        # --- extra features (model-agnostic) ---
        pad_and_fill(m_mass),      # 4
        pad_and_fill(m_dxy),       # 5
        pad_and_fill(m_z0),        # 6
        pad_and_fill(log_pt_rel),  # 7
        pad_and_fill(deta),        # 8
        pad_and_fill(dphi),        # 9
        pad_and_fill(m_w),         # 10
        pad_and_fill(log_dr),      # 11
        #pad_and_fill(m_id),        # 12 (temporary, removed after one-hot)
    ]

    x_ini = np.stack(
        [ak.to_numpy(ak.flatten(f, axis=1)) for f in feature_list],
        axis=-1,
    )

    # ------------------------------------------------------------
    # [TAU CHANGE] particle-ID encoding (same call, but more important!)
    # π0 → photons are critical for τs
    # ------------------------------------------------------------
    flat_ids = x_ini[..., -1]
    one_hot_ids = one_hot_encode_l1_puppi(flat_ids, n_classes=5)

    X = np.concatenate([x_ini[..., :-1], one_hot_ids], axis=-1)

    # ------------------------------------------------------------
    # [TAU CHANGE] τ–jet matching for labels
    # ------------------------------------------------------------
    matched_gen_tau = gen_tau_to_jets(
    gen_tau,
    l1_jets,
    dr_max=0.3,
    )

    # Continuous regression target: gen tau pT
    reco_pt = ak.flatten(l1_jets.pt, axis=None)
    gen_pt = ak.fill_none(matched_gen_tau.pt, np.nan)
    

    gen_pt_flat = ak.flatten(gen_pt, axis=None)

    response = gen_pt_flat / np.maximum(reco_pt, 1e-3)
    Y = ak.to_numpy(response)

    # ------------------------------------------------------------
    # Particle mask
    # ------------------------------------------------------------
    n_actual = ak.num(matched_cands, axis=2)  
    n_actual_flat = ak.to_numpy(ak.flatten(n_actual, axis=1))

    particle_mask = np.zeros((X.shape[0], n_constituents), dtype=bool)
    for i in range(X.shape[0]):
        particle_mask[i, : min(n_actual_flat[i], n_constituents)] = True

    # Remove empty jets
    valid = (~np.isnan(Y)) & (n_actual_flat >= min_constituents)
    X = X[valid]
    Y = Y[valid]
    particle_mask = particle_mask[valid]

    return X, Y, particle_mask

def generate_dataset(config_path,
    output_file="l1_tau_training_data_pf_reg.npz",data_dir = "/vols/cms/jleonhol/l1ds/samples/phase2_msc/htt/",collections_to_load=None,
    num_constituents=12,          # τs need fewer constituents
    collection_key="l1_pf",
    min_constituents=1,
    on_signal=True,):
    with open(config_path, "r") as f:
        config = json.load(f)

    root_files = sorted(
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.endswith(".root")
    )

    if collections_to_load is None:
        collections_to_load = [
            config[collection_key]["collection_name"],
            config["l1_ng"]["collection_name"],
            "GenPart",
        ]

    all_X, all_y, all_masks = [], [], []

    for root_file in tqdm(root_files):
        config["file_pattern"] = root_file

        X_chunk, y_chunk, mask_chunk = process_batch(
            config=config,
            collections_to_load=collections_to_load,
            n_constituents=num_constituents,
            min_constituents=min_constituents,
            collection_key=collection_key,
            cluster_using_fastjet=True,
            cluster_dist_param=0.4,   # τ-friendly R
        )

        if len(X_chunk) == 0:
            continue

        all_X.append(X_chunk)
        all_y.append(y_chunk)
        all_masks.append(mask_chunk)

        print(f"  Processed {len(X_chunk)} tau-jet candidates")

    # ------------------------------------------------------------
    # Concatenate
    # ------------------------------------------------------------
    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    mask = np.concatenate(all_masks, axis=0)

    # ------------------------------------------------------------
    # Jet-level kinematics (from constituent sums)
    # ------------------------------------------------------------
    vecs = vector.array(
        {
            "mass": X[:, :, 4],
            "pt":   X[:, :, 0],
            "eta":  X[:, :, 1],
            "phi":  X[:, :, 2],
        }
    )

    jet_vecs = vecs.sum(axis=1)
    jet_pt = jet_vecs.pt
    jet_eta = jet_vecs.eta

    # ------------------------------------------------------------
    # Kinematic reweighting
    # ------------------------------------------------------------
    print("Assigning regression weights...")
    weights = np.ones_like(y, dtype=np.float32)

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------
    print(f"Saving dataset to {output_file}")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  mask shape: {mask.shape}")

    np.savez_compressed(
        output_file,
        x=X,
        y=y,
        mask=mask,
        jet_pt=jet_pt,
        jet_eta=jet_eta,
        weights=weights,
    )

    print("Done.")

if __name__ == "__main__":
    argparse = argparse.ArgumentParser(
        description="Generate L1 Tau Dataset for ParT Training"
    )
    argparse.add_argument(
        "--config",
        type=str,
        default="Higgstau.json",
        help="Path to the configuration JSON file.",
    )
    argparse.add_argument(
        "--output",
        type=str,
        default="/home/hep/al3622/tau-analysis/l1_tau_training_data_pf_reg.npz",
        help="Output NPZ file name.",
    )
    argparse.add_argument(
        "--data_dir",
        type=str,
        default="/vols/cms/jleonhol/l1ds/samples/phase2_msc/htt",
        help="Directory containing ROOT files.",
    )
    argparse.add_argument(
        "--num_constituents",
        type=int,
        default=12,
        help="Number of constituents per jet.",
    )
    argparse.add_argument(
        "--collection_key",
        type=str,
        default="l1_pf",
        help="Key for the L1 candidate collection to use.",
    )
    argparse.add_argument(
        "--on_signal",
        type=bool,
        default=True,
        help="Whether to apply kinematic reweighting to signal (True) or background (False).",
    )
    argparse.add_argument(
        "--higgs_mode",
        type=bool,
        default=False,
        help="Whether to process the dataset for Higgs tagging.",
    )
    args = argparse.parse_args()

    generate_dataset(
        config_path=args.config,
        output_file=args.output,
        data_dir=args.data_dir,
        num_constituents=args.num_constituents,
        collection_key=args.collection_key,
        min_constituents=1,
        on_signal=args.on_signal,
    )