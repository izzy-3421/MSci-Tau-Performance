import os
import json
import numpy as np
import awkward as ak
import vector
import fastjet
import argparse
import glob as glob

from tqdm import tqdm

from tauhelpers import (load_and_prepare_data,
    select_gen_taus,
    apply_custom_cuts,
    one_hot_encode_l1_puppi,
    select_gen_Higgs, get_purity_mask_cross_matched)

import psutil
import copy
import gc

def print_memory(label=""):
    process = psutil.Process(os.getpid())
    mem = process.memory_info().rss / 1e9
    print(f"[MEM] {label}: {mem:.2f} GB")

ak.behavior.update(vector.backends.awkward.behavior)

def compute_kinematic_weights(pt, eta, y, n_bins_pt=60, n_bins_eta=40, max_pt=300, clip_max=30.0,
    on_signal=True, sample_weights=None, flatten_both=False, iterative=False,
    flatten_n_bins_pt=40, flatten_n_bins_eta=20, flatten_min_count=10, percentile=99.9
):
    """
    Calculates per-jet kinematic weights.

    Default mode (flatten_both=False):
        Makes Signal (y=1) kinematics match Background (y=0).
        Weight = P(k|B) / P(k|S) applied to Signal events.
        Background events get weight = 1.0.

    Flat spectrum mode (flatten_both=True):
        Reweights **both** signal and background to a flat pT-eta distribution.
        Weight = 1 / P(k|class) for each class independently.
        sample_weights are ignored in this mode.
        Iterative option alternately flattens pT and eta until convergence.
        Non-iterative option applies a single-pass 2D flattening with log-spaced pT bins.

    Parameters
    ----------
    sample_weights : np.ndarray, optional
        Per-jet sample weights (e.g. QCD cross-section weights for background).
        Used when building the pT-eta histograms so that the background
        distribution reflects the true (weighted) QCD spectrum.
        Ignored when flatten_both=True.
    flatten_both : bool
        If True, reweight both classes to flat pT-eta distributions
        independently.  No cross-section weights are used.
    iterative : bool
        If True, use a form of the sinkhorn algorithm to flatten the 1D pt and eta distributions
        If False, use a 2d Histogram based reweighting scheme to flatten the distributions
    flatten_n_bins_pt : int
        Number of pT bins for flatten mode (coarser than default to avoid
        low-statistics bins).  Uses log-spaced bins.
    flatten_n_bins_eta : int
        Number of eta bins for flatten mode.
    flatten_min_count : int
        Minimum number of jets in a bin for it to receive a non-zero weight.
        Bins below this threshold get weight = 0.
    """

    pt_cap = np.percentile(pt, 99.5)
    pt = np.minimum(pt, pt_cap)
    # 1. Define Bins
    pt_bins = np.linspace(0, max_pt, n_bins_pt + 1)
    eta_bins = np.linspace(-2.5, 2.5, n_bins_eta + 1)

    # 2. Split Data
    sig_mask = y == 1
    bkg_mask = y == 0

    pt_sig, eta_sig = pt[sig_mask], eta[sig_mask]
    pt_bkg, eta_bkg = pt[bkg_mask], eta[bkg_mask]

    # 3. Index arrays for all events
    pt_idx = np.clip(np.searchsorted(pt_bins, pt) - 1, 0, n_bins_pt - 1)
    eta_idx = np.clip(np.searchsorted(eta_bins, eta) - 1, 0, n_bins_eta - 1)

    if flatten_both:
        # ----- Flat spectrum mode (iterative 1D reweighting) -----
        # Alternately flatten pT (log-spaced bins) and eta (linear bins)
        # until both 1D projections converge to flat.  This handles
        # correlations between pT and eta (e.g., high-pT jets being
        # more central) that break simple factorized approaches.
        #
        # If iterative, then
            # Each iteration:
            #   1. Compute 1D weighted pT histogram → correction = target / count
            #   2. Multiply per-jet weight by pT correction
            #   3. Compute 1D weighted eta histogram → correction = target / count
            #   4. Multiply per-jet weight by eta correction
            # Converges in ~5-10 iterations.  Bins below min_count get weight 0.
        # else:
        #  Single-pass 2D flattening → sparse bins get weight 0, outliers get last-bin weight.
        # pT range is capped at the 99th percentile to avoid sparse extreme
        # tail bins that can never reach the target under clip_max.  Jets
        # above the cap get the weight of the last populated pT bin so they
        # participate in training with a sensible weight.  Sparse bins
        # (below min_count) get interpolated weights from neighbours.
        n_iters = 10
        print(f"  [flatten_both] Iterative 1D reweighting ({n_iters} iterations)")

        # Log-spaced pT bins: from min jet pT to 99th percentile
        pt_lo = max(pt[pt > 0].min(), 1.0)
        pt_99 = np.percentile(pt, percentile)
        pt_hi = pt_99 * 1.01
        flat_pt_bins = np.geomspace(pt[pt > 0].min(), np.percentile(pt, percentile) * 1.01, flatten_n_bins_pt + 1)
        flat_eta_bins = np.linspace(-2.5, 2.5, flatten_n_bins_eta + 1)
        print(f"  pT bins:  {flatten_n_bins_pt} log-spaced [{pt_lo:.1f}, {pt_hi:.1f}] GeV  (99th pctl: {pt_99:.1f})")
        print(f"  eta bins: {flatten_n_bins_eta} linear [-2.5, 2.5]")

        def _bin_idx(vals, bins, n_bins):
            return np.clip(np.searchsorted(bins, vals) - 1, 0, n_bins - 1)
        if iterative:
            def _flatten_class(pt_cls, eta_cls, min_count):
                """Iteratively flatten pT and eta for one class.

                After convergence:
                - Sparse pT/eta bins (< min_count jets) get weights
                interpolated from neighbouring populated bins.
                - Outlier jets (pT > 99th pctl) get the weight of the
                last populated pT bin (combined with their eta weight).
                """
                n_jets = len(pt_cls)
                w = np.ones(n_jets, dtype=np.float64)
                pt_idx = _bin_idx(pt_cls, flat_pt_bins, flatten_n_bins_pt)
                eta_idx = _bin_idx(eta_cls, flat_eta_bins, flatten_n_bins_eta)

                alive = np.ones(n_jets, dtype=bool)
                outlier = pt_cls > pt_99
                alive &= ~outlier

                for it in range(n_iters):
                    # --- pT correction ---
                    H_pt = np.zeros(flatten_n_bins_pt, dtype=np.float64)
                    np.add.at(H_pt, pt_idx, w * alive)
                    ok_pt = H_pt >= min_count
                    if ok_pt.any():
                        target_pt = np.median(H_pt[ok_pt])
                        corr_pt = np.ones(flatten_n_bins_pt, dtype=np.float64)
                        corr_pt[ok_pt] = target_pt / H_pt[ok_pt]
                        corr_pt[~ok_pt] = 0.0
                        w *= corr_pt[pt_idx]
                        alive &= (corr_pt[pt_idx] > 0)

                    # --- eta correction ---
                    H_eta = np.zeros(flatten_n_bins_eta, dtype=np.float64)
                    np.add.at(H_eta, eta_idx, w * alive)
                    ok_eta = H_eta >= min_count
                    if ok_eta.any():
                        target_eta = np.median(H_eta[ok_eta])
                        corr_eta = np.ones(flatten_n_bins_eta, dtype=np.float64)
                        corr_eta[ok_eta] = target_eta / H_eta[ok_eta]
                        corr_eta[~ok_eta] = 0.0
                        w *= corr_eta[eta_idx]
                        alive &= (corr_eta[eta_idx] > 0)

                # ---- Post-processing: interpolate sparse bins, fix outliers ----
                # Build per-bin mean weight maps from converged alive jets.
                def _bin_mean(idx_arr, n_bins):
                    wsum = np.zeros(n_bins, dtype=np.float64)
                    cnt = np.zeros(n_bins, dtype=np.float64)
                    np.add.at(wsum, idx_arr[alive], w[alive])
                    np.add.at(cnt, idx_arr[alive], 1)
                    mean_w = np.zeros(n_bins, dtype=np.float64)
                    pop = cnt > 0
                    mean_w[pop] = wsum[pop] / cnt[pop]
                    return mean_w, pop

                def _interp_gaps(mean_w, pop):
                    """Fill gaps by linear interpolation; edges use nearest."""
                    if pop.all() or not pop.any():
                        return mean_w
                    filled = mean_w.copy()
                    pi, ui = np.where(pop)[0], np.where(~pop)[0]
                    filled[ui] = np.interp(ui, pi, mean_w[pi])
                    return filled

                pt_mean, pt_pop = _bin_mean(pt_idx, flatten_n_bins_pt)
                eta_mean, eta_pop = _bin_mean(eta_idx, flatten_n_bins_eta)
                pt_filled = _interp_gaps(pt_mean, pt_pop)
                eta_filled = _interp_gaps(eta_mean, eta_pop)

                # Global alive-jet scale factors for factored reconstruction
                global_mean = w[alive].mean() if alive.any() else 1.0
                pt_pop_mean = pt_mean[pt_pop].mean() if pt_pop.any() else 1.0
                eta_pop_mean = eta_mean[eta_pop].mean() if eta_pop.any() else 1.0

                def _reconstruct(pt_w, eta_w):
                    """Reconstruct weight from 1D maps, scaled to alive level."""
                    return (pt_w / max(pt_pop_mean, 1e-12)
                            * eta_w / max(eta_pop_mean, 1e-12)
                            * global_mean)

                # Sparse-bin jets: interpolated weight from neighbours
                sparse = ~alive & ~outlier
                if sparse.any():
                    w[sparse] = _reconstruct(
                        pt_filled[pt_idx[sparse]],
                        eta_filled[eta_idx[sparse]],
                    )

                # Outlier jets: use last pT bin weight × their eta correction
                if outlier.any():
                    w[outlier] = _reconstruct(
                        pt_filled[-1],               # last (highest) pT bin
                        eta_filled[eta_idx[outlier]],
                    )

                return w.astype(np.float32), int(sparse.sum()), int(outlier.sum())
            
            w_sig, n_sig_sparse, n_sig_outlier = _flatten_class(pt_sig, eta_sig, flatten_min_count)
            w_bkg, n_bkg_sparse, n_bkg_outlier = _flatten_class(pt_bkg, eta_bkg, flatten_min_count)
            
            print(f"  min_count threshold: {flatten_min_count}")
            print(f"  Sig — {n_sig_outlier} outliers (last-bin wt), "
                f"{n_sig_sparse} sparse-bin jets (interpolated)")
            print(f"  Bkg — {n_bkg_outlier} outliers (last-bin wt), "
                f"{n_bkg_sparse} sparse-bin jets (interpolated)")
        else: 
            def _flatten_class(pt, eta):
                """Single-pass 2D flattening."""
                # 2D histogram counts for this class
                h_ij, _, _ = np.histogram2d(pt, eta, bins=[flat_pt_bins, flat_eta_bins], density=False)
                h_ij = np.where(h_ij == 0, np.inf, h_ij)  # Avoid division by zero; these bins will get zero weight
                w_ij = np.where(h_ij > 0, 1.0 / h_ij, 0)
                pt_idx = np.clip(np.digitize(pt, flat_pt_bins) - 1, 0, flatten_n_bins_pt - 2)
                eta_idx = np.clip(np.digitize(eta, flat_eta_bins) - 1, 0, flatten_n_bins_eta - 2)
                w = w_ij[pt_idx, eta_idx]
                max_w = np.percentile(w[w > 0], percentile)
                w = np.clip(w, 0, max_w)

                # w = w / np.mean(w[jet_pt <= np.percentile(jet_pt, percentile)])  # Normalize to mean weight in the reweighting range
                w = w / np.mean(w)

                return w

            w_sig = _flatten_class(pt_sig, eta_sig)
            w_bkg = _flatten_class(pt_bkg, eta_bkg)

        final_weights = np.ones_like(y, dtype=np.float32)
        final_weights[sig_mask] = w_sig
        final_weights[bkg_mask] = w_bkg
        final_weights = np.clip(final_weights, 0.0, clip_max)

        # Diagnostics
        n_sig_total, n_bkg_total = len(pt_sig), len(pt_bkg)
        print(f"  Signal  — mean: {final_weights[sig_mask].mean():.3f}, "
              f"max: {final_weights[sig_mask].max():.3f}")
        print(f"  Bkg     — mean: {final_weights[bkg_mask].mean():.3f}, "
              f"max: {final_weights[bkg_mask].max():.3f}")
        return final_weights

    # ----- Default mode: match one class to the other -----
    # Per-class sample weights for histogram construction
    w_sig = None if sample_weights is None else sample_weights[sig_mask]
    w_bkg = None if sample_weights is None else sample_weights[bkg_mask]

    H_sig, _, _ = np.histogram2d(
        pt_sig, eta_sig, bins=[pt_bins, eta_bins], density=True, weights=w_sig
    )
    H_bkg, _, _ = np.histogram2d(
        pt_bkg, eta_bkg, bins=[pt_bins, eta_bins], density=True, weights=w_bkg
    )

    H_sig = np.maximum(H_sig, 1e-10)
    H_bkg = np.maximum(H_bkg, 1e-10)
    H_sig = H_sig / np.sum(H_sig)
    H_bkg = H_bkg / np.sum(H_bkg)

    # 4. Calculate Ratio Map: P(B) / P(S)
    # This is the weight we need to apply to Signal to make it look like Bkg
    if on_signal:
        ratio_map = np.divide(H_bkg, H_sig)
    else:
        ratio_map = np.divide(H_sig, H_bkg)

    all_weights = ratio_map[pt_idx, eta_idx]

    final_weights = np.ones_like(y, dtype=np.float32)
    if on_signal:
        final_weights[sig_mask] = all_weights[sig_mask]
    else:
        final_weights[bkg_mask] = all_weights[bkg_mask]

    final_weights = np.clip(final_weights, 0.01, clip_max)

    if not on_signal:
        print(f"Weight Statistics (Background only):")
        print(f"  Mean: {np.mean(final_weights[bkg_mask]):.3f}")
        print(f"  Max:  {np.max(final_weights[bkg_mask]):.3f}")
    else:
        print("Kinematic Weight Summary:")
        print(f"  Signal mean weight: {final_weights[sig_mask].mean():.3f}")
        print(f"  Signal max weight:  {final_weights[sig_mask].max():.3f}")
        print(f"  Background mean:    {final_weights[bkg_mask].mean():.3f}")
        print(f"  Background max:     {final_weights[bkg_mask].max():.3f}")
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


def extract_features(l1_jets, matched_cands, n_constituents, min_constituents=1):
    """
    Extract constituent-level features from clustered jets and build
    the flat numpy arrays (X, particle_mask) needed for training.

    Parameters
    ----------
    l1_jets : ak.Array
        Jagged array of jets with fields pt, eta, phi, mass (events, jets).
    matched_cands : ak.Array
        Jagged array of constituents (events, jets, constituents) with fields
        vector.{pt,eta,phi,mass}, dxy, z0, charge, puppiWeight, id.
    n_constituents : int
        Number of constituents to pad/clip to.
    min_constituents : int
        Minimum real constituents per jet; jets below this are flagged.

    Returns
    -------
    X : np.ndarray, shape (n_jets, n_constituents, n_features)
    particle_mask : np.ndarray, shape (n_jets, n_constituents)
    valid_jets : np.ndarray[bool], shape (n_jets,)
        Mask of jets passing the min_constituents cut (not yet applied).
    """
    j_pt = l1_jets.pt[:, :, None]
    j_eta = l1_jets.eta[:, :, None]
    j_phi = l1_jets.phi[:, :, None]

    # Constituent 4-vector
    m_pt = matched_cands.vector.pt
    m_eta = matched_cands.vector.eta
    m_phi = matched_cands.vector.phi
    m_mass = matched_cands.vector.mass

    # Impact parameters
    m_dxy = matched_cands.dxy
    m_z0 = matched_cands.z0

    # Charge
    m_charge = matched_cands.charge

    # log pT relative to jet
    log_pt_rel = np.log(np.maximum(m_pt, 1e-3) / np.maximum(j_pt, 1e-3))

    # pt_frac = m_pt / np.maximum(j_pt, 1e-6)
    # dr = np.sqrt(deta**2 + dphi**2)
    # is_charged = (m_charge != 0).astype(float)

    # Delta Eta / Phi
    deta = m_eta - j_eta
    dphi = m_phi - j_phi
    dphi = (dphi + np.pi) % (2 * np.pi) - np.pi  # Wrap to [-pi, pi]

    # Puppi weight
    m_w = matched_cands.puppiWeight

    # Log Delta R
    log_dr = np.log(np.maximum(np.sqrt(deta**2 + dphi**2), 1e-3))

    # Particle id (will be one-hot encoded)
    m_id = matched_cands.id

    matched_cands = matched_cands[
    ak.argsort(matched_cands.vector.pt, axis=2, ascending=False)
    ]
    def pad_and_fill(arr, target=n_constituents):
        return ak.fill_none(ak.pad_none(arr, target, axis=2, clip=True), 0.0)

    feature_list = [
        # pad_and_fill(m_mass),
        # pad_and_fill(m_pt),
        # pad_and_fill(m_eta),
        # pad_and_fill(m_phi),
        # pad_and_fill(m_dxy),
        # pad_and_fill(m_z0),
        # pad_and_fill(m_charge),
        # pad_and_fill(log_pt_rel),
        # pad_and_fill(deta),
        # pad_and_fill(dphi),
        # pad_and_fill(m_w),
        # pad_and_fill(log_dr),
        # pad_and_fill(m_id),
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
        pad_and_fill(m_id),        # 12 (temporary, removed after one-hot)
    ]

    x_ini = np.stack(
        [ak.to_numpy(ak.flatten(f, axis=1)) for f in feature_list], axis=-1
    )
    flat_ids = x_ini[..., -1]
    one_hot_ids = one_hot_encode_l1_puppi(flat_ids, n_classes=5)
    # X = np.concatenate([x_ini[..., :-1], one_hot_ids], axis=-1)
    continuous = x_ini[..., :-1]

    # concatenate continuous + encoded IDs
    X = np.concatenate([continuous, one_hot_ids], axis=-1)

    # Particle mask: True for real constituents, False for padding
    n_actual_constituents = ak.num(matched_cands, axis=2)  # (events, jets)
    n_actual_flat = ak.to_numpy(ak.flatten(n_actual_constituents, axis=1))

    particle_mask = np.zeros((X.shape[0], n_constituents), dtype=bool)
    for i in range(X.shape[0]):
        n_real = min(n_actual_flat[i], n_constituents)
        particle_mask[i, :n_real] = True

    # Valid-jet mask (not yet applied — caller decides)
    valid_jets = n_actual_flat >= min_constituents
    n_removed = (~valid_jets).sum()
    if n_removed > 0:
        print(f"  Removing {n_removed} jets with < {min_constituents} constituents")

    return X, particle_mask, valid_jets



def process_batch(config,
    collections_to_load=None,
    n_constituents=16,              # [TAU CHANGE] taus have fewer constituents
    min_constituents=1,
    collection_key="l1_pf",
    cluster_using_fastjet=True,
    cluster_dist_param=0.4, pure_background=False):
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
        pad_and_fill(m_id),        # 12 (temporary, removed after one-hot)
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
    continuous = x_ini[..., :-1]

    # concatenate continuous + encoded IDs
    X = np.concatenate([continuous, one_hot_ids], axis=-1)

    

    # X = np.concatenate([x_ini[..., :-1], one_hot_ids], axis=-1)

    # ------------------------------------------------------------
    # [TAU CHANGE] τ–jet matching for labels
    # ------------------------------------------------------------
    # X, particle_mask, valid_jets = extract_features(
    # l1_jets,
    # matched_cands,
    # n_constituents,
    # min_constituents,
    # )

    if not pure_background:
        is_tau = get_purity_mask_cross_matched(
            gen_tau,
            l1_jets,
            # dr_max=0.3,          # tighter τ matching
            # one_to_one=True      # avoid double-counting taus
        )

        labels = ak.values_astype(is_tau, np.float32)
    else:
        labels = ak.zeros_like(l1_jets.pt, dtype=np.float32)
    Y = ak.to_numpy(ak.flatten(labels, axis=None))

    # ------------------------------------------------------------
    # Particle mask
    # ------------------------------------------------------------
    n_actual = ak.num(matched_cands, axis=2)  
    n_actual_flat = ak.to_numpy(ak.flatten(n_actual, axis=1))

    particle_mask = np.zeros((X.shape[0], n_constituents), dtype=bool)
    for i in range(X.shape[0]):
        particle_mask[i, : min(n_actual_flat[i], n_constituents)] = True

    # Remove empty jets
    valid = n_actual_flat >= min_constituents
    X = X[valid]
    Y = Y[valid]
    particle_mask = particle_mask[valid]
    # X = X[valid_jets]
    # Y = Y[valid_jets]
    # particle_mask = particle_mask[valid_jets]

    return X, Y, particle_mask


def process_batch_qcd(config,
    qcd_weight,
    collections_to_load=None,
    n_constituents=16,
    min_constituents=1,
    collection_key="l1_pf",
    cluster_using_fastjet=True,
    cluster_dist_param=0.4,
    chunk_size=50_000,
):
    """
    Process QCD ROOT files for tau-tagging background.

    All jets in QCD are labelled background (y = 0).
    """

    import uproot

    file_pattern = config["file_pattern"]
    tree_name = config["tree_name"]
    max_events = config["max_events"]

    if collections_to_load is None:
        collections_to_load = [
            config[collection_key]["collection_name"],
        ]

    try:
        with uproot.open(f"{file_pattern}:{tree_name}") as tree:
            total_events = tree.num_entries
    except Exception:
        total_events = None

    if max_events is not None and total_events is not None:
        total_events = min(int(max_events), total_events)
    elif max_events is not None:
        total_events = int(max_events)

    if total_events is None:
        chunk_boundaries = [(None, None)]
    else:
        chunk_boundaries = [
            (start, min(start + chunk_size, total_events))
            for start in range(0, total_events, chunk_size)
        ]

    chunk_X, chunk_Y, chunk_mask, chunk_w = [], [], [], []

    for start, stop in chunk_boundaries:

        chunk_cfg = dict(config)
        chunk_cfg["max_events"] = stop

        events = load_and_prepare_data(
            file_pattern,
            tree_name,
            collections_to_load,
            max_events=stop,
            correct_pt=False,
            CONFIG=chunk_cfg,
        )

        if start is not None and start > 0:
            events = events[start:]

        if len(events) == 0:
            continue

        print(f"  QCD chunk events {start}-{stop} ({len(events)} events)")

        # --------------------------------------------------------
        # Cluster jets
        # --------------------------------------------------------
        if cluster_using_fastjet:

            clustered_jets = cluster_candidates(
                events,
                config,
                collection_key,
                dist_param=cluster_dist_param,
            )

            sorted_indices = ak.argsort(clustered_jets.pt, axis=1, ascending=False)
            l1_jets = clustered_jets[sorted_indices]

            matched_cands = l1_jets.constituents

            const_pt_sort = ak.argsort(matched_cands.pt, axis=2, ascending=False)
            matched_cands = matched_cands[const_pt_sort]

        else:
            raise NotImplementedError(
                "Non-fastjet clustering not implemented"
            )

        # --------------------------------------------------------
        # Feature extraction
        # --------------------------------------------------------
        if len(l1_jets) == 0 or len(matched_cands) == 0:
            continue
        X, particle_mask, valid_jets = extract_features(
            l1_jets,
            matched_cands,
            n_constituents,
            min_constituents,
        )

        # --------------------------------------------------------
        # Background labels
        # --------------------------------------------------------
        X = X[valid_jets]
        particle_mask = particle_mask[valid_jets]

        labels_flat = np.zeros(len(X), dtype=np.float32)

        n_total = len(labels_flat)

        print(f"    {n_total} valid QCD jets (all background)")

        if n_total > 0:
            chunk_X.append(X)
            chunk_Y.append(labels_flat)
            chunk_mask.append(particle_mask)
            chunk_w.append(np.full(n_total, qcd_weight, dtype=np.float32))

        del events, l1_jets, matched_cands

    if len(chunk_X) == 0:
        empty_X = np.empty((0, n_constituents, 0), dtype=np.float32)
        return (
            empty_X,
            np.empty(0, dtype=np.float32),
            np.empty((0, n_constituents), dtype=bool),
            np.empty(0, dtype=np.float32),
        )

    return (
        np.concatenate(chunk_X, axis=0),
        np.concatenate(chunk_Y, axis=0),
        np.concatenate(chunk_mask, axis=0),
        np.concatenate(chunk_w, axis=0),
    )

# def generate_dataset_qcd(
#     config_path,
#     output_file="l1_tau_qcd_training_data_pf.npz",
#     signal_data_dir="/vols/cms/jleonhol/l1ds/samples/phase2_msc/htt",
#     collections_to_load=None,
#     num_constituents=16,
#     collection_key="l1_pf",
#     min_constituents=1,
#     cluster_dist_param=0.4,
#     flatten_spectrum=False,
#     on_signal=True,
# ):
#     """
#     Build a tau-tagging dataset:

#         Signal      = jets matched to gen hadronic taus
#         Background  = jets from QCD samples

#     QCD samples are processed in pT bins and carry cross-section weights
#     so the combined background reproduces the inclusive QCD spectrum.
#     """

#     # ------------------------------------------------------------
#     # Load configuration
#     # ------------------------------------------------------------
#     with open(config_path, "r") as f:
#         config = json.load(f)

#     coll_list = collections_to_load or [
#         config[collection_key]["collection_name"],
#         "GenPart",
#     ]

#     # ============================================================
#     # SIGNAL (tau samples)
#     # ============================================================
#     print("=" * 60)
#     print("Processing TAU SIGNAL samples")
#     print("=" * 60)

#     signal_root_files = sorted(
#         [
#             os.path.join(signal_data_dir, f)
#             for f in os.listdir(signal_data_dir)
#             if f.endswith(".root")
#         ]
#     )

#     all_X_sig, all_y_sig, all_masks_sig = [], [], []

#     for root_file in tqdm(signal_root_files, desc="Signal files"):

#         config["file_pattern"] = root_file

#         X_chunk, y_chunk, mask_chunk = process_batch(
#             config=config,
#             collections_to_load=coll_list,
#             n_constituents=num_constituents,
#             min_constituents=min_constituents,
#             collection_key=collection_key,
#             cluster_dist_param=cluster_dist_param,
#         )

#         sig_sel = y_chunk == 1

#         # all_X_sig.append(X_chunk[sig_sel])
#         # all_y_sig.append(y_chunk[sig_sel])
#         # all_masks_sig.append(mask_chunk[sig_sel])
#         sig_X = X_chunk[sig_sel]
#         sig_y = y_chunk[sig_sel]
#         sig_mask = mask_chunk[sig_sel]

#         all_X_sig.append(sig_X)
#         all_y_sig.append(sig_y)
#         all_masks_sig.append(sig_mask)
#         del X_chunk, y_chunk, mask_chunk

#         print(f"  Tau jets in batch: {int(sig_sel.sum())}")

#     X_sig = np.concatenate(all_X_sig, axis=0)
#     Y_sig = np.concatenate(all_y_sig, axis=0)
#     mask_sig = np.concatenate(all_masks_sig, axis=0)

#     print(f"\nTotal tau signal jets: {len(Y_sig)}")

#     del all_X_sig, all_y_sig, all_masks_sig

#     # ============================================================
#     # BACKGROUND (QCD samples)
#     # ============================================================
#     print("\n" + "=" * 60)
#     print("Processing QCD BACKGROUND")
#     print("=" * 60)

#     qcd_config = config["QCD_background"]

#     all_X_qcd, all_y_qcd, all_masks_qcd, all_qcd_weights = [], [], [], []

#     for bin_name, bin_cfg in qcd_config.items():

#         print(f"\n--- QCD bin: {bin_name} ---")

#         qcd_files = sorted(glob.glob(bin_cfg["file_pattern"]))

#         for qcd_file in tqdm(qcd_files, desc=f"QCD {bin_name}"):

#             qcd_cfg = dict(config)
#             qcd_cfg["file_pattern"] = qcd_file
#             qcd_cfg["tree_name"] = bin_cfg["tree_name"]
#             qcd_cfg["max_events"] = bin_cfg["max_events"]

#             X_chunk, y_chunk, mask_chunk, w_chunk = process_batch_qcd(
#                 config=qcd_cfg,
#                 qcd_weight=bin_cfg["weight"],
#                 collections_to_load=coll_list,
#                 n_constituents=num_constituents,
#                 min_constituents=min_constituents,
#                 collection_key=collection_key,
#                 cluster_dist_param=cluster_dist_param,
#             )

#             if len(X_chunk) > 0:

#                 all_X_qcd.append(X_chunk)
#                 all_y_qcd.append(y_chunk)
#                 all_masks_qcd.append(mask_chunk)
#                 all_qcd_weights.append(w_chunk)
#                 n_sig_chunk = int((y_chunk == 1).sum())
#                 n_bkg_chunk = int((y_chunk == 0).sum())
#                 print(f"  QCD jets in batch: {len(X_chunk)} "
#                       f"({n_sig_chunk} b-signal, {n_bkg_chunk} background)")
#             del X_chunk, y_chunk, mask_chunk, w_chunk # free memory before next file

#     print(f"\nFinished processing QCD bins. Combining data...")
#     X_qcd = np.concatenate(all_X_qcd, axis=0)
#     del all_X_qcd  # free memory
#     print(f"Deleted intermediate QCD data to free memory.")
#     Y_qcd = np.concatenate(all_y_qcd, axis=0)
#     del all_y_qcd
#     print(f"Deleted intermediate QCD labels to free memory.")
#     mask_qcd = np.concatenate(all_masks_qcd, axis=0)
#     del all_masks_qcd
#     print(f"Deleted intermediate QCD masks to free memory.")
#     qcd_weights = np.concatenate(all_qcd_weights, axis=0)
#     del all_qcd_weights
#     print(f"Deleted intermediate QCD weights to free memory.")

#     n_qcd_sig = int((Y_qcd == 1).sum())
#     n_qcd_bkg = int((Y_qcd == 0).sum())
#     print(f"\nTotal QCD jets: {len(Y_qcd)}")
#     print(f"  b-matched (signal): {n_qcd_sig}")
#     print(f"  unmatched (background): {n_qcd_bkg}")

#     # ============================================================
#     # COMBINE SIGNAL + BACKGROUND
#     # ============================================================
#     print("\n" + "=" * 60)
#     print("Combining datasets")
#     print("=" * 60)
#     n_sig = len(Y_sig)
#     n_qcd = len(Y_qcd)

#     final_X = np.concatenate([X_sig, X_qcd], axis=0)
#     del X_sig, X_qcd
#     final_y = np.concatenate([Y_sig, Y_qcd], axis=0)
#     del Y_sig, Y_qcd
#     final_mask = np.concatenate([mask_sig, mask_qcd], axis=0)
#     del mask_sig, mask_qcd

#     sample_weights = np.concatenate(
#         [
#             np.ones(n_sig, dtype=np.float32),
#             qcd_weights,
#         ],
#         axis=0,
#     )

#     print(f"Total jets: {len(final_y)}")
#     print(f"  Signal jets: {int((final_y == 1).sum())}")
#     print(f"  Background jets: {int((final_y == 0).sum())}")

#     # ------------------------------------------------------------
#     # Jet kinematics (reconstructed from constituents)
#     # ------------------------------------------------------------
#     jet_vecs = vector.array(
#         {
#             "mass": final_X[:, :, 4],
#             "pt": final_X[:, :, 0],
#             "eta": final_X[:, :, 1],
#             "phi": final_X[:, :, 2],
#         }
#     )

#     jet_4vec = jet_vecs.sum(axis=1)

#     jet_pt = jet_4vec.pt
#     jet_eta = jet_4vec.eta

#     # ------------------------------------------------------------
#     # Kinematic reweighting
#     # ------------------------------------------------------------
#     print("Computing kinematic weights...")

#     if flatten_spectrum:

#         kinematic_weights = compute_kinematic_weights(
#             jet_pt,
#             jet_eta,
#             final_y,
#             flatten_both=True,
#         )

#         raw_weights = kinematic_weights.copy()

#     else:

#         kinematic_weights = compute_kinematic_weights(
#             jet_pt,
#             jet_eta,
#             final_y,
#             on_signal=on_signal,
#             sample_weights=sample_weights,
#         )

#         raw_weights = (kinematic_weights * sample_weights).astype(np.float32)

#     # Normalize weights per class
#     sig_mask = final_y == 1
#     bkg_mask = final_y == 0

#     sig_mean = raw_weights[sig_mask].mean()
#     bkg_mean = raw_weights[bkg_mask].mean()

#     final_weights = raw_weights.copy()
#     final_weights[sig_mask] /= sig_mean
#     final_weights[bkg_mask] /= bkg_mean

#     # ------------------------------------------------------------
#     # Save dataset
#     # ------------------------------------------------------------
#     print(f"\nSaving dataset to {output_file}")

#     np.savez_compressed(
#         output_file,
#         x=final_X,
#         y=final_y,
#         mask=final_mask,
#         jet_pt=jet_pt,
#         jet_eta=jet_eta,
#         weights=final_weights,
#         weights_raw=raw_weights,
#         qcd_weights=sample_weights,
#     )

def process_qcd(config,
    qcd_config,
    coll_list,
    num_constituents,
    min_constituents,
    collection_key,
    cluster_dist_param,
    output_dir="qcd_chunks",
):

    os.makedirs(output_dir, exist_ok=True)

    saved_chunks = []

    for bin_name, bin_cfg in qcd_config.items():

        print(f"\n========== QCD bin: {bin_name} ==========")

        qcd_files = sorted(glob.glob(bin_cfg["file_pattern"]))

        for i, qcd_file in enumerate(tqdm(qcd_files, desc=f"QCD {bin_name}")):

            print(f"\nProcessing {qcd_file}")
            print_memory("before process_batch")

            qcd_cfg = copy.deepcopy(config)
            qcd_cfg["file_pattern"] = qcd_file
            qcd_cfg["tree_name"] = bin_cfg["tree_name"]
            qcd_cfg["max_events"] = bin_cfg["max_events"]

            X_chunk, y_chunk, mask_chunk, w_chunk = process_batch_qcd(
                config=qcd_cfg,
                qcd_weight=bin_cfg["weight"],
                collections_to_load=coll_list,
                n_constituents=num_constituents,
                min_constituents=min_constituents,
                collection_key=collection_key,
                cluster_dist_param=cluster_dist_param,
            )

            print_memory("after process_batch")

            if len(X_chunk) == 0:
                continue

            chunk_file = os.path.join(
                output_dir, f"{bin_name}_chunk_{i}.npz"
            )

            print(f"Saving chunk → {chunk_file}")

            np.savez(
                chunk_file,
                x=X_chunk.astype(np.float32),
                y=y_chunk,
                mask=mask_chunk,
                weights=w_chunk,
            )

            saved_chunks.append(chunk_file)

            del X_chunk, y_chunk, mask_chunk, w_chunk
            gc.collect()

            print_memory("after save & cleanup")

    return saved_chunks

def generate_dataset_qcd(
    config_path,
    output_file="l1_tau_training_data_pf_qcd.npz",
    signal_data_dir="/vols/cms/jleonhol/l1ds/samples/phase2_msc/htt",
    collections_to_load=None,
    num_constituents=16,
    collection_key="l1_pf",
    min_constituents=1,
    cluster_dist_param=0.4,
    flatten_spectrum=False,
    on_signal=True,
):
    """
    Build a tau-tagging dataset:

        Signal      = jets matched to gen hadronic taus
        Background  = jets from QCD samples

    QCD samples are processed in pT bins and carry cross-section weights
    so the combined background reproduces the inclusive QCD spectrum.
    """

    # ------------------------------------------------------------
    # Load configuration
    # ------------------------------------------------------------
    with open(config_path, "r") as f:
        config = json.load(f)

    coll_list = collections_to_load or [
        config[collection_key]["collection_name"],
        "GenPart",
    ]

    # ============================================================
    # SIGNAL (tau samples)
    # ============================================================
    print("=" * 60)
    print("Processing TAU SIGNAL samples")
    print("=" * 60)

    signal_root_files = sorted(
        [
            os.path.join(signal_data_dir, f)
            for f in os.listdir(signal_data_dir)
            if f.endswith(".root")
        ]
    )

    all_X_sig, all_y_sig, all_masks_sig = [], [], []

    for root_file in tqdm(signal_root_files, desc="Signal files"):

        config["file_pattern"] = root_file

        X_chunk, y_chunk, mask_chunk = process_batch(
            config=config,
            collections_to_load=coll_list,
            n_constituents=num_constituents,
            min_constituents=min_constituents,
            collection_key=collection_key,
            cluster_dist_param=cluster_dist_param,
        )

        sig_sel = y_chunk == 1

        # all_X_sig.append(X_chunk[sig_sel])
        # all_y_sig.append(y_chunk[sig_sel])
        # all_masks_sig.append(mask_chunk[sig_sel])
        sig_X = X_chunk[sig_sel]
        sig_y = y_chunk[sig_sel]
        sig_mask = mask_chunk[sig_sel]

        all_X_sig.append(sig_X)
        all_y_sig.append(sig_y)
        all_masks_sig.append(sig_mask)
        del X_chunk, y_chunk, mask_chunk

        print(f"  Tau jets in batch: {int(sig_sel.sum())}")

    X_sig = np.concatenate(all_X_sig, axis=0)
    Y_sig = np.concatenate(all_y_sig, axis=0)
    mask_sig = np.concatenate(all_masks_sig, axis=0)

    print(f"\nTotal tau signal jets: {len(Y_sig)}")

    del all_X_sig, all_y_sig, all_masks_sig

    print("\n" + "=" * 60)
    print("Processing QCD BACKGROUND")
    print("=" * 60)
    saved_qcd = process_qcd(
    config=config,
    qcd_config=config["QCD_background"],
    coll_list=coll_list,
    num_constituents=num_constituents,
    min_constituents=min_constituents,
    collection_key=collection_key,
    cluster_dist_param=cluster_dist_param,
    )

    # ============================================================
    # LOAD AND COMBINE QCD BINS
    # ============================================================
    print("\nCombining saved QCD bins")

    X_qcd_list = []
    Y_qcd_list = []
    mask_qcd_list = []
    w_qcd_list = []

    for chunk_file in tqdm(saved_qcd, desc="Loading chunks"):

        with np.load(chunk_file) as data:
            X_qcd_list.append(data["x"])
            Y_qcd_list.append(data["y"])
            mask_qcd_list.append(data["mask"])
            w_qcd_list.append(data["weights"])

    X_qcd = np.concatenate(X_qcd_list)
    Y_qcd = np.concatenate(Y_qcd_list)
    mask_qcd = np.concatenate(mask_qcd_list)
    qcd_weights = np.concatenate(w_qcd_list)


    del X_qcd_list, Y_qcd_list, mask_qcd_list, w_qcd_list

    print(f"Total QCD jets: {len(Y_qcd)}")

    # ============================================================
    # COMBINE SIGNAL + BACKGROUND
    # ============================================================
    print("\nCombining signal and background")

    n_sig = len(Y_sig)

    final_X = np.concatenate([X_sig, X_qcd])
    final_y = np.concatenate([Y_sig, Y_qcd])
    final_mask = np.concatenate([mask_sig, mask_qcd])

    sample_weights = np.concatenate(
        [
            np.ones(n_sig, dtype=np.float32),
            qcd_weights,
        ]
    )

    del X_sig, Y_sig, mask_sig
    del X_qcd, Y_qcd, mask_qcd

    print(f"Total jets: {len(final_y)}")

    # ============================================================
    # JET KINEMATICS
    # ============================================================
    jet_vecs = vector.array(
        {   "mass": final_X[:, :, 4],
            "pt": final_X[:, :, 0],
            "eta": final_X[:, :, 1],
            "phi": final_X[:, :, 2],
            
        }
    )

    jet_4vec = jet_vecs.sum(axis=1)

    jet_pt = jet_4vec.pt
    jet_eta = jet_4vec.eta

    # ============================================================
    # KINEMATIC REWEIGHTING
    # ============================================================
    print("Computing kinematic weights...")

    if flatten_spectrum:

        kinematic_weights = compute_kinematic_weights(
            jet_pt,
            jet_eta,
            final_y,
            flatten_both=True,
        )

        raw_weights = kinematic_weights.copy()

    else:

        kinematic_weights = compute_kinematic_weights(
            jet_pt,
            jet_eta,
            final_y,
            on_signal=on_signal,
            sample_weights=sample_weights,
        )

        raw_weights = (kinematic_weights * sample_weights).astype(np.float32)

    sig_mask = final_y == 1
    bkg_mask = final_y == 0

    final_weights = raw_weights.copy()

    final_weights[sig_mask] /= raw_weights[sig_mask].mean()
    final_weights[bkg_mask] /= raw_weights[bkg_mask].mean()

    # ============================================================
    # SAVE FINAL DATASET
    # ============================================================
    print(f"\nSaving dataset → {output_file}")

    np.savez_compressed(
        output_file,
        x=final_X,
        y=final_y,
        mask=final_mask,
        jet_pt=jet_pt,
        jet_eta=jet_eta,
        weights=final_weights,
        weights_raw=raw_weights,
        qcd_weights=sample_weights,
    )

    print("Dataset saved successfully.")

def generate_dataset(config_path,
    output_file="l1_tau_training_data_pf_qcd.npz",data_dir = "/rds/general/user/al3622/home/tau-analysis/tau-analysis/clustering_data",collections_to_load=None,
    num_constituents=12,          # τs need fewer constituents
    collection_key="l1_pf",
    min_constituents=1,
    on_signal=True,):
    with open(config_path, "r") as f:
        config = json.load(f)

    # root_files = sorted(
    #     os.path.join(data_dir, f)
    #     for f in os.listdir(data_dir)
    #     if f.endswith(".root")
    # )
    signal_dir = os.path.join(data_dir, "htt")
    qcd_dir =  [
        "QCD_Pt-20To30",
        "QCD_Pt-30To50",
        "QCD_Pt-50To80",
        "QCD_Pt-80To120",
        "QCD_Pt-120To170",
        "QCD_Pt-170To300",
        "QCD_Pt-300To470",
        "QCD_Pt-470To600",
        "QCD_Pt-600ToInf",]
    cross_sections = {"QCD_Pt-20To30": 4.329e8,
            "QCD_Pt-30To50": 1.172e8,
            "QCD_Pt-50To80": 1.749e7,
            "QCD_Pt-80To120": 2.657e6,
            "QCD_Pt-120To170": 4.678e5,
            "QCD_Pt-170To300": 1.203e5,
            "QCD_Pt-300To470": 8.157e3,
            "QCD_Pt-470To600": 6.831e2,
            "QCD_Pt-600ToInf": 2.41e2,}
    if collections_to_load is None:
        collections_to_load = [
            config[collection_key]["collection_name"],
            config["l1_ng"]["collection_name"],
            "GenPart",
        ]

    all_X, all_y, all_masks = [], [], []
    all_sample_weights = []

    # for root_file in tqdm(root_files):
    #     config["file_pattern"] = root_file

    #     X_chunk, y_chunk, mask_chunk = process_batch(
    #         config=config,
    #         collections_to_load=collections_to_load,
    #         n_constituents=num_constituents,
    #         min_constituents=min_constituents,
    #         collection_key=collection_key,
    #         cluster_using_fastjet=True,
    #         cluster_dist_param=0.4,   # τ-friendly R
    #     )

        # if len(X_chunk) == 0:
        #     continue

        # all_X.append(X_chunk)
        # all_y.append(y_chunk)
        # all_masks.append(mask_chunk)

        # print(f"  Processed {len(X_chunk)} tau-jet candidates")

    print("Processing signal(htt)...")

    signal_files = sorted(
        os.path.join(signal_dir, f)
        for f in os.listdir(signal_dir)
        if f.endswith(".root")
    )

    for root_file in tqdm(signal_files):
        config["file_pattern"] = root_file

        X_chunk, y_chunk, mask_chunk = process_batch(
            config=config,
            collections_to_load=collections_to_load,
            n_constituents=num_constituents,
            min_constituents=min_constituents,
            collection_key=collection_key,
            cluster_using_fastjet=True,
            cluster_dist_param=0.4,
            pure_background=False,
        )
        if len(X_chunk) == 0:
            continue

        weight_array = np.ones(len(y_chunk))
        all_X.append(X_chunk)
        all_y.append(y_chunk)
        all_masks.append(mask_chunk)
        all_sample_weights.append(weight_array)

    print("Processing QCD background...")

    for qcd_subdir in qcd_dir:

        qcd_path = os.path.join(data_dir, qcd_subdir)

        if not os.path.exists(qcd_path):
            continue
        bin_X = []
        bin_y = []
        bin_masks = []
        n_generated_total = 0

        qcd_files = sorted(
            os.path.join(qcd_path, f)
            for f in os.listdir(qcd_path)
            if f.endswith(".root")
        )

        for root_file in tqdm(qcd_files):

            config["file_pattern"] = root_file

            X_chunk, y_chunk, mask_chunk = process_batch(
                config=config,
                collections_to_load=collections_to_load,
                n_constituents=num_constituents,
                min_constituents=min_constituents,
                collection_key=collection_key,
                cluster_using_fastjet=True,
                cluster_dist_param=0.4,
                pure_background=True
            )
            if len(X_chunk) == 0:
                continue
            n_generated_total += len(y_chunk)

            # all_X.append(X_chunk)
            # all_y.append(y_chunk)
            # all_masks.append(mask_chunk)
            bin_X.append(X_chunk)
            bin_y.append(y_chunk)
            bin_masks.append(mask_chunk)

        if n_generated_total == 0:
            continue

        sample_weight = cross_sections[qcd_subdir] / n_generated_total

        # Assign same weight to all jets in this bin
        for X_chunk, y_chunk, mask_chunk in zip(bin_X, bin_y, bin_masks):

            weight_array = np.full(len(y_chunk), sample_weight)

            all_X.append(X_chunk)
            all_y.append(y_chunk)
            all_masks.append(mask_chunk)
            all_sample_weights.append(weight_array)

    # ------------------------------------------------------------
    # Concatenate
    # ------------------------------------------------------------
    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    mask = np.concatenate(all_masks, axis=0)
    sample_weights = np.concatenate(all_sample_weights)


    print("Total jets:", len(y))
    print("Signal jets:", np.sum(y == 1))
    print("Background jets:", np.sum(y == 0))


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
    print("Computing kinematic weights...")
    k_weights = compute_kinematic_weights(
    jet_pt,
    jet_eta,
    y,
    on_signal=on_signal,
)
    weights = k_weights * sample_weights

    print("Weight mean:", np.mean(weights))
    print("Weight max:", np.max(weights))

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
        default="/rds/general/user/al3622/home/tau-analysis/tau-analysis/l1_tau_training_data_pf_qcd.npz",
        help="Output NPZ file name.",
    )
    argparse.add_argument(
        "--data_dir",
        type=str,
        default="/rds/general/user/al3622/home/tau-analysis/tau-analysis/clustering_data",#"/vols/cms/jleonhol/l1ds/samples/phase2_msc/htt",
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
    argparse.add_argument(
        "--use_qcd_background",
        type=bool,
        default=False,
        help="Use QCD pT-binned samples as background instead of unmatched signal-file jets.",
    )
    argparse.add_argument(
        "--flatten_spectrum",
        type=bool,
        default=False,
        help="Reweight both signal and background to flat pT-eta distributions. "
             "QCD cross-section weights are ignored; final weights are purely kinematic.",
    )
    args = argparse.parse_args()

    # generate_dataset(
    #     config_path=args.config,
    #     output_file=args.output,
    #     data_dir=args.data_dir,
    #     num_constituents=args.num_constituents,
    #     collection_key=args.collection_key,
    #     min_constituents=1,
    #     on_signal=args.on_signal,
    # )
    print(f"Configuration:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")

    if args.use_qcd_background:
        generate_dataset_qcd(
            config_path=args.config,
            output_file=args.output,
            signal_data_dir=args.data_dir,
            num_constituents=args.num_constituents,
            collection_key=args.collection_key,
            min_constituents=1,
            on_signal=args.on_signal,
            flatten_spectrum=args.flatten_spectrum,
        )
    else:
        generate_dataset(
            config_path=args.config,
            output_file=args.output,
            data_dir=args.data_dir,
            num_constituents=args.num_constituents,
            collection_key=args.collection_key,
            min_constituents=1,
            on_signal=args.on_signal,
            higgs_mode=args.higgs_mode,
        )
