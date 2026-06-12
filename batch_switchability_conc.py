"""
Batch switchability analysis based on normalised delta concentrations.

Normalised delta
----------------
For each species P at each grid point g:

    norm_delta_P(g) = (final_P(g) - init_P(g)) / sum_init(g)

where sum_init(g) = sum of initial concentrations of all reactant species
at grid point g.  For non-reactant species init_P = 0, so norm_delta_P =
final_P / sum_init.  For reactant species init_P > 0, so norm_delta_P can
be negative (net consumed).

norm_delta ranges are not bounded to [0,1] like yield, but values > 1 would
mean a species accumulated more mass than the total input, which is impossible
in a closed system — so norm_delta is in (-1, 1] in practice.

Dominance
---------
Species P is strictly dominant at grid point g if:
    norm_delta_P(g) > norm_delta_Q(g)  for ALL other species Q

Only species with norm_delta > 0 (net produced) can be dominant.
If multiple species tie for the maximum norm_delta, no species is dominant
at that grid point.

Top-2 species S1, S2
---------------------
Among all strictly dominant species, S1 has the largest maximum norm_delta
in its strict dominance region; S2 has the second largest.

high_conc_switchable
---------------------
True when the CRN is switchable AND max_norm_delta(S1) >= threshold
AND max_norm_delta(S2) >= threshold, where threshold defaults to 0.1
(meaning each dominant product must accumulate at least 10% of the
total input in its best conditions).

switch_ratio1, switch_ratio2, switchability_degree
---------------------------------------------------
Identical in structure to batch_switchability3.py but using norm_delta
instead of yield.  switch_ratio1 = max of norm_delta_S1 / norm_delta_S2
over grid points where norm_delta_S1 >= threshold.

Output CSV columns
------------------
    filebase, crn_index, reactants (pipe-separated),
    dominant_species, max_norm_deltas, dominant_counts  (all pipe-separated),
    n_valid_points, n_grid_points,
    switchable, high_conc_switchable,
    conc1, conc2  (reactant initial concentrations at best-ratio points),
    switch_ratio1, switch_ratio2, switchability_degree

Internal separator: '|' for all multi-value fields (avoids CSV corruption).

Usage
-----
    python batch_switchability_conc.py <folder> <output_csv>
                                       [--suffix_meta _meta.parquet]
                                       [--suffix_crns _crns.parquet]
                                       [--threshold 0.1]
"""

import io
import os
import sys
import csv
import argparse

import numpy as np
import pandas as pd


EPS = 1e-8   # floor for denominators


# =============================================================================
# Array deserialisation
# =============================================================================

def bytes_to_array(b):
    return np.load(io.BytesIO(b))['arr']


# =============================================================================
# Core per-CRN computation
# =============================================================================

def crn_switchability_conc(final_conc_arr, species, reactants, conc_grid,
                            threshold=0.1):
    """
    Compute switchability summary based on normalised delta concentrations.

    Parameters
    ----------
    final_conc_arr : np.ndarray, shape (num_c,)*n_reactants + (n_species,)
                     Final concentrations from ODE integration.
                     NaN where integration failed.
    species        : list[str], ordered species names (last axis)
    reactants      : list[str], ordered reactant names (grid axes)
    conc_grid      : 1-D np.ndarray, shared concentration grid values
    threshold      : float, minimum norm_delta for chemical interest

    Returns
    -------
    dict with all output fields, multi-value fields joined by '|'.
    """
    n_species   = len(species)
    n_reactants = len(reactants)
    num_c       = len(conc_grid)
    grid_shape  = final_conc_arr.shape[:-1]    # (num_c,) * n_reactants
    n_grid      = int(np.prod(grid_shape))

    # Indices of reactant species within the `species` list.
    # Used to compute init concentrations and sum_init at each grid point.
    reactant_indices = [species.index(r) for r in reactants]

    # ------------------------------------------------------------------
    # Build initial concentration array, same shape as final_conc_arr.
    # Reactant species k varies along axis k of the grid; all others are 0.
    # This mirrors the logic in nets_final_cons.py and stats scripts.
    # ------------------------------------------------------------------
    init_arr = np.zeros_like(final_conc_arr)
    for k, s_idx in enumerate(reactant_indices):
        # Reshape conc_grid so it broadcasts along axis k only
        reshape      = [1] * n_reactants + [1]   # +1 for species axis
        reshape[k]   = num_c
        grid_vals    = conc_grid.reshape(reshape) # shape e.g. (5,1,1,1)
        # Assign to the species slice: all grid positions, species s_idx
        init_arr[..., s_idx] = np.broadcast_to(
            grid_vals.squeeze(-1),                # drop trailing species dim
            grid_shape
        )

    # sum_init(g) = sum of initial concentrations of reactants at grid point g.
    # Shape: grid_shape.  Always > 0 because c_min = 0.1 > 0.
    sum_init = init_arr[..., reactant_indices].sum(axis=-1)  # shape: grid_shape

    # ------------------------------------------------------------------
    # Compute norm_delta for every species at every grid point.
    # norm_delta_P(g) = (final_P(g) - init_P(g)) / sum_init(g)
    # NaN in final_conc propagates — integration failures stay NaN.
    # ------------------------------------------------------------------
    # Expand sum_init to broadcast against the species axis
    sum_init_expanded = sum_init[..., np.newaxis]   # shape: grid_shape + (1,)
    norm_delta = (final_conc_arr - init_arr) / sum_init_expanded
    # shape: (num_c,)*n_reactants + (n_species,)

    # ------------------------------------------------------------------
    # Flatten grid axes for row-oriented operations.
    # nd_flat[grid_point, species_index]
    # ------------------------------------------------------------------
    nd_flat   = norm_delta.ravel().reshape(n_grid, n_species)
    raw_final = final_conc_arr.ravel().reshape(n_grid, n_species)

    # valid_flat: grid points where at least one species has norm_delta > 0
    # (at least one species was net produced).
    # We treat NaN as "not produced" — np.nanmax handles this.
    valid_flat = np.array([
        np.any(np.isfinite(nd_flat[g]) & (nd_flat[g] > 0))
        for g in range(n_grid)
    ], dtype=bool)
    n_valid = int(np.sum(valid_flat))

    empty = _empty_result(n_grid)
    if n_valid == 0:
        return empty

    # ------------------------------------------------------------------
    # Strict dominance: build a working copy with NaN and non-positive
    # norm_delta replaced by -inf so argmax / partition work cleanly.
    # ------------------------------------------------------------------
    nd_work = nd_flat.copy()
    nd_work[~np.isfinite(nd_work)] = -np.inf
    nd_work[nd_work <= 0]          = -np.inf

    # Largest and second-largest norm_delta at each grid point.
    # np.partition with kth=[-2,-1] guarantees both positions are correct.
    if n_species >= 2:
        partitioned = np.partition(nd_work, [-2, -1], axis=1)
        best_vals   = partitioned[:, -1]
        second_vals = partitioned[:, -2]
    else:
        best_vals   = nd_work[:, 0]
        second_vals = np.full(n_grid, -np.inf)

    # Strict dominance: best must strictly exceed second by more than EPS.
    # Tied grid points (two species share the maximum) belong to no region.
    strictly_dominant_mask = valid_flat & (best_vals > second_vals + EPS)

    dominant_idx = np.where(
        strictly_dominant_mask,
        np.argmax(nd_work, axis=1),
        -1
    )

    # ------------------------------------------------------------------
    # Identify all strictly dominant species, their counts, and their
    # maximum norm_delta within their dominance regions.
    # ------------------------------------------------------------------
    dom_species_indices = sorted(
        set(dominant_idx[strictly_dominant_mask].tolist())
    )
    k = len(dom_species_indices)

    if k == 0:
        return empty

    dominant_counts = [
        int(np.sum(dominant_idx == s_idx))
        for s_idx in dom_species_indices
    ]

    # Max norm_delta of each dominant species within its strict dominance region
    max_nd_in_region = []
    for s_idx in dom_species_indices:
        region_mask = dominant_idx == s_idx
        nd_in_region = nd_flat[region_mask, s_idx]
        finite_vals  = nd_in_region[np.isfinite(nd_in_region) & (nd_in_region > 0)]
        max_nd_in_region.append(
            float(np.max(finite_vals)) if len(finite_vals) > 0 else np.nan
        )

    switchable = (k >= 2)

    dominant_species_str = '|'.join(species[i] for i in dom_species_indices)
    max_nd_str           = '|'.join(
        f"{v:.6f}" if np.isfinite(v) else 'nan'
        for v in max_nd_in_region
    )
    dominant_counts_str  = '|'.join(str(c) for c in dominant_counts)

    if not switchable:
        return {
            'dominant_species'    : dominant_species_str,
            'max_norm_deltas'     : max_nd_str,
            'dominant_counts'     : dominant_counts_str,
            'n_valid_points'      : n_valid,
            'n_grid_points'       : n_grid,
            'switchable'          : False,
            'high_conc_switchable': False,
            'conc1'               : '',
            'conc2'               : '',
            'switch_ratio1'       : np.nan,
            'switch_ratio2'       : np.nan,
            'switchability_degree': np.nan,
        }

    # ------------------------------------------------------------------
    # Top-2 dominant species S1 (largest max_nd) and S2 (second largest).
    # All dominant species are reported in output columns; only S1 and S2
    # are used for the switchability degree.
    # ------------------------------------------------------------------
    ranked = sorted(
        zip(max_nd_in_region, dom_species_indices),
        key=lambda x: (x[0] if np.isfinite(x[0]) else -np.inf),
        reverse=True
    )
    max_nd_S1, idx_S1 = ranked[0]
    max_nd_S2, idx_S2 = ranked[1]

    # high_conc_switchable: both top-2 must reach the threshold
    high_conc_switchable = (
        np.isfinite(max_nd_S1) and max_nd_S1 >= threshold and
        np.isfinite(max_nd_S2) and max_nd_S2 >= threshold
    )

    if not high_conc_switchable:
        return {
            'dominant_species'    : dominant_species_str,
            'max_norm_deltas'     : max_nd_str,
            'dominant_counts'     : dominant_counts_str,
            'n_valid_points'      : n_valid,
            'n_grid_points'       : n_grid,
            'switchable'          : True,
            'high_conc_switchable': False,
            'conc1'               : '',
            'conc2'               : '',
            'switch_ratio1'       : np.nan,
            'switch_ratio2'       : np.nan,
            'switchability_degree': np.nan,
        }

    # ------------------------------------------------------------------
    # switch_ratio1: max of norm_delta_S1 / norm_delta_S2
    #   over grid points where norm_delta_S1 >= threshold.
    #
    # switch_ratio2: max of norm_delta_S2 / norm_delta_S1
    #   over grid points where norm_delta_S2 >= threshold.
    #
    # Both regions are guaranteed non-empty: max_nd_S1 >= threshold means
    # S1 reaches the threshold somewhere in its strict dominance region,
    # which is a subset of the full concentration space.
    # ------------------------------------------------------------------
    nd_S1      = nd_flat[:, idx_S1]
    nd_S2      = nd_flat[:, idx_S2]
    nd_S1_safe = np.where(np.isfinite(nd_S1) & (nd_S1 > 0), nd_S1, 0.0)
    nd_S2_safe = np.where(np.isfinite(nd_S2) & (nd_S2 > 0), nd_S2, 0.0)

    region1_mask = np.isfinite(nd_S1) & (nd_S1 >= threshold)
    region2_mask = np.isfinite(nd_S2) & (nd_S2 >= threshold)

    def make_conc_str(flat_idx):
        """
        Convert a flat grid index back to reactant initial concentration
        strings, e.g. 's3|0.1|s4|0.5'.
        """
        grid_idx = np.unravel_index(flat_idx, grid_shape)
        parts = []
        for k_r, sp in enumerate(reactants):
            parts.append(sp)
            parts.append(f"{conc_grid[grid_idx[k_r]]:.4g}")
        return '|'.join(parts)

    # --- switch_ratio1 ---
    # Guaranteed non-empty: max_nd_S1 >= threshold is achieved in S1's
    # strict dominance region, which satisfies the region1_mask condition.
    ratios1       = nd_S1_safe[region1_mask] / np.maximum(nd_S2_safe[region1_mask], EPS)
    best1         = int(np.argmax(ratios1))
    switch_ratio1 = float(ratios1[best1])
    flat_idx1     = np.where(region1_mask)[0][best1]
    conc1_str     = make_conc_str(flat_idx1)

    # --- switch_ratio2 ---
    ratios2       = nd_S2_safe[region2_mask] / np.maximum(nd_S1_safe[region2_mask], EPS)
    best2         = int(np.argmax(ratios2))
    switch_ratio2 = float(ratios2[best2])
    flat_idx2     = np.where(region2_mask)[0][best2]
    conc2_str     = make_conc_str(flat_idx2)

    # switchability_degree = sqrt(r1 * r2).
    # Both ratios must be strictly > 1: ratio <= 1 means the species is
    # not more selective than the other at its best point — no switching signal.
    if switch_ratio1 > 1.0 + EPS and switch_ratio2 > 1.0 + EPS:
        switchability_degree = float(np.sqrt(switch_ratio1 * switch_ratio2))
    else:
        switchability_degree = np.nan

    return {
        'dominant_species'    : dominant_species_str,
        'max_norm_deltas'     : max_nd_str,
        'dominant_counts'     : dominant_counts_str,
        'n_valid_points'      : n_valid,
        'n_grid_points'       : n_grid,
        'switchable'          : True,
        'high_conc_switchable': True,
        'conc1'               : conc1_str,
        'conc2'               : conc2_str,
        'switch_ratio1'       : switch_ratio1,
        'switch_ratio2'       : switch_ratio2,
        'switchability_degree': switchability_degree,
    }


def _empty_result(n_grid):
    return {
        'dominant_species'    : '',
        'max_norm_deltas'     : '',
        'dominant_counts'     : '',
        'n_valid_points'      : 0,
        'n_grid_points'       : n_grid,
        'switchable'          : False,
        'high_conc_switchable': False,
        'conc1'               : '',
        'conc2'               : '',
        'switch_ratio1'       : np.nan,
        'switch_ratio2'       : np.nan,
        'switchability_degree': np.nan,
    }


# =============================================================================
# Process one file pair
# =============================================================================

def process_file_pair(filebase, meta_path, crns_path, threshold):
    try:
        meta      = pd.read_parquet(meta_path).iloc[0]
        species   = list(meta['species'])
        conc_grid = bytes_to_array(meta['conc_grid'])
    except Exception as e:
        print(f"  ERROR reading meta {meta_path}: {e}", file=sys.stderr)
        return []

    try:
        crns_df = pd.read_parquet(crns_path)
    except Exception as e:
        print(f"  ERROR reading crns {crns_path}: {e}", file=sys.stderr)
        return []

    rows = []
    for crn_index, row in crns_df.iterrows():
        reactants = list(row['reactants'])
        try:
            final_conc_arr = bytes_to_array(row['final_conc'])
        except Exception as e:
            print(f"  ERROR deserialising row {crn_index} in {crns_path}: {e}",
                  file=sys.stderr)
            continue

        sw = crn_switchability_conc(
            final_conc_arr, species, reactants, conc_grid, threshold)

        rows.append({
            'filebase'            : filebase,
            'crn_index'           : crn_index,
            'reactants'           : '|'.join(reactants),
            'dominant_species'    : sw['dominant_species'],
            'max_norm_deltas'     : sw['max_norm_deltas'],
            'dominant_counts'     : sw['dominant_counts'],
            'n_valid_points'      : sw['n_valid_points'],
            'n_grid_points'       : sw['n_grid_points'],
            'switchable'          : sw['switchable'],
            'high_conc_switchable': sw['high_conc_switchable'],
            'conc1'               : sw['conc1'],
            'conc2'               : sw['conc2'],
            'switch_ratio1'       : sw['switch_ratio1'],
            'switch_ratio2'       : sw['switch_ratio2'],
            'switchability_degree': sw['switchability_degree'],
        })

    return rows


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Batch switchability analysis using normalised delta '
                    'concentrations instead of yields.'
    )
    parser.add_argument('folder',     type=str,
                        help='Directory containing meta and crns parquet pairs.')
    parser.add_argument('output_csv', type=str,
                        help='Output CSV path.')
    parser.add_argument('--suffix_meta', type=str, default='_meta.parquet')
    parser.add_argument('--suffix_crns', type=str, default='_crns.parquet')
    parser.add_argument('--threshold',   type=float, default=0.1,
                        help='Minimum norm_delta for high_conc_switchable '
                             '(default 0.1 = 10%% of total input).')
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        raise NotADirectoryError(f"Folder not found: {args.folder}")

    meta_files = sorted(
        f for f in os.listdir(args.folder)
        if f.endswith(args.suffix_meta)
    )
    if not meta_files:
        print(f"No files ending with '{args.suffix_meta}' found.",
              file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(meta_files)} meta file(s).", flush=True)
    print(f"norm_delta threshold: {args.threshold}", flush=True)

    col_order = [
        'filebase', 'crn_index', 'reactants',
        'dominant_species', 'max_norm_deltas', 'dominant_counts',
        'n_valid_points', 'n_grid_points',
        'switchable', 'high_conc_switchable',
        'conc1', 'conc2',
        'switch_ratio1', 'switch_ratio2', 'switchability_degree',
    ]

    with open(args.output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(col_order)

    total_crns    = 0
    total_sw      = 0
    total_hiy_sw  = 0

    for meta_filename in meta_files:
        filebase  = meta_filename[: -len(args.suffix_meta)]
        meta_path = os.path.join(args.folder, meta_filename)
        crns_path = os.path.join(args.folder, filebase + args.suffix_crns)

        if not os.path.exists(crns_path):
            print(f"  SKIP {filebase}: no matching crns file", flush=True)
            continue

        print(f"  Processing {filebase} ...", flush=True)

        rows = process_file_pair(filebase, meta_path, crns_path, args.threshold)
        if not rows:
            continue

        chunk_df = pd.DataFrame(rows)[col_order]
        chunk_df.to_csv(args.output_csv, mode='a', header=False,
                        index=False, float_format='%.6f')

        n_sw    = int(chunk_df['switchable'].sum())
        n_hi_sw = int(chunk_df['high_conc_switchable'].sum())
        total_crns   += len(rows)
        total_sw     += n_sw
        total_hiy_sw += n_hi_sw
        print(f"    {len(rows)} CRNs | {n_sw} switchable | "
              f"{n_hi_sw} high_conc_switchable", flush=True)

    print(f"\nTotal CRNs              : {total_crns}", flush=True)
    print(f"Total switchable        : {total_sw}", flush=True)
    print(f"Total high_conc_sw      : {total_hiy_sw}", flush=True)
    print(f"Output                  : {args.output_csv}", flush=True)


if __name__ == '__main__':
    main()
