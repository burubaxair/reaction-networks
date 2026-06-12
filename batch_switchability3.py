"""
Batch switchability analysis with a clean degree-of-switchability metric.

Key definitions
---------------
Strict dominance:
    Species P is strictly dominant at grid point g if
        yield_P(g) > yield_Q(g)  for ALL other species Q with finite yield.
    Tied grid points (two or more species share the maximum yield) do not
    belong to any species' dominance region.

Switchable CRN:
    A CRN is switchable if at least two distinct species are each strictly
    dominant at one or more grid points.

Top-2 species (S1, S2):
    Among all strictly dominant species, S1 has the largest maximum yield
    in its strict dominance region; S2 has the second largest.
    All strictly dominant species are reported in the output columns but
    only S1 and S2 are used for the switchability degree.

high_yield_switchable:
    True when the CRN is switchable AND max_yield(S1) >= 0.5
    AND max_yield(S2) >= 0.5.  Only these CRNs receive a finite
    switchability_degree.

switch_ratio1:
    Among all grid points where yield_S1(g) >= 0.5,
    max over g of  yield_S1(g) / max(yield_S2(g), eps).
    Must be strictly > 1; if not, switchability_degree is NaN.

switch_ratio2:
    Among all grid points where yield_S2(g) >= 0.5,
    max over g of  yield_S2(g) / max(yield_S1(g), eps).
    Must be strictly > 1; if not, switchability_degree is NaN.

switchability_degree:
    sqrt(switch_ratio1 * switch_ratio2).
    NaN when not high_yield_switchable or either ratio <= 1.
    Never equals 1 by construction: if either ratio is 1, the yields of S1
    and S2 are equal at the best point, meaning no strict selectivity exists,
    and NaN is returned.

Internal separator:
    Fields that contain multiple values (dominant_species, max_yields,
    dominant_counts, conc1, conc2) use '|' as an internal separator
    instead of ',' to avoid CSV column-count corruption.

Output CSV columns
------------------
    filebase            base name of the file pair
    crn_index           0-based row index in the yields file
    reactants           '|'-separated reactant species names
    dominant_species    '|'-separated names of all strictly dominant species
    max_yields          '|'-separated max yields in each species' strict
                        dominance region (same order as dominant_species)
    dominant_counts     '|'-separated grid-point counts per dominant species
                        (number of grid points where each species is
                        strictly dominant)
    n_valid_points      grid points with at least one finite positive yield
    n_grid_points       total grid points
    switchable          True / False
    high_yield_switchable  True / False (switchable AND both top-2 >= 0.5)
    conc1               concentrations of reactants at the grid point where
                        switch_ratio1 is achieved (e.g. s3|0.1|s4|0.5)
    conc2               same for switch_ratio2
    switch_ratio1       max yield_S1 / yield_S2 in region where yield_S1>=0.5
    switch_ratio2       max yield_S2 / yield_S1 in region where yield_S2>=0.5
    switchability_degree  sqrt(switch_ratio1 * switch_ratio2); NaN if either
                          ratio <= 1 or not high_yield_switchable

Usage
-----
    python batch_switchability3.py <folder> <output_csv>
                                   [--suffix_meta _meta.parquet]
                                   [--suffix_ylds  _ylds.parquet]
"""

import io
import os
import sys
import csv
import argparse

import numpy as np
import pandas as pd


HIGH_YIELD_THRESHOLD = 0.5   # minimum yield to be chemically interesting
EPS                  = 1e-8  # floor for denominators (avoids division by zero)


# =============================================================================
# Array deserialisation
# =============================================================================

def bytes_to_array(b):
    return np.load(io.BytesIO(b))['arr']


# =============================================================================
# Core per-CRN computation
# =============================================================================

def crn_switchability(yield_arr, species, reactants, conc_grid):
    """
    Compute the full switchability summary for one CRN.

    Parameters
    ----------
    yield_arr  : np.ndarray, shape (num_c,)*n_reactants + (n_species,)
    species    : list[str], ordered species names (last axis of yield_arr)
    reactants  : list[str], ordered reactant names (grid axes of yield_arr)
    conc_grid  : 1-D np.ndarray, concentration grid values

    Returns
    -------
    dict — keys match the output CSV columns (minus filebase/crn_index).
    All multi-value fields use '|' as the internal separator.
    """
    import itertools

    n_species   = len(species)
    n_reactants = len(reactants)
    num_c       = len(conc_grid)
    grid_shape  = yield_arr.shape[:-1]       # (num_c,) * n_reactants
    n_grid      = int(np.prod(grid_shape))

    # ------------------------------------------------------------------
    # Build a working copy where NaN and non-positive yields become -inf.
    # This lets us use np.argmax / np.max without NaN contamination while
    # preserving the original values for threshold comparisons.
    # ------------------------------------------------------------------
    y = yield_arr.copy()
    y[~np.isfinite(y)] = -np.inf
    y[y <= 0]          = -np.inf
    y[y >= 1.001]      = -np.inf

    # Flatten grid axes for row-oriented operations:
    #   y_flat[grid_point, species_index]
    y_flat   = y.ravel().reshape(n_grid, n_species)
    raw_flat = yield_arr.ravel().reshape(n_grid, n_species)  # original values

    # valid_flat: grid points where at least one species has a positive yield
    valid_flat = np.any(y_flat > -np.inf, axis=1)
    n_valid    = int(np.sum(valid_flat))

    empty = _empty_result(n_grid)
    if n_valid == 0:
        return empty

    # ------------------------------------------------------------------
    # Determine strict dominance at every valid grid point.
    #
    # A species is strictly dominant at g if its yield is the unique
    # maximum — i.e. argmax is unique.  We detect ties by checking
    # whether the best yield equals the second-best yield.
    #
    # np.partition with kth=[-2, -1] ensures both the largest and
    # second-largest values are correct.
    # ------------------------------------------------------------------
    if n_species >= 2:
        partitioned = np.partition(y_flat, [-2, -1], axis=1)
        best_vals   = partitioned[:, -1]    # largest yield at each grid point
        second_vals = partitioned[:, -2]    # second-largest yield
    else:
        best_vals   = y_flat[:, 0]
        second_vals = np.full(n_grid, -np.inf)

    # A grid point has a strictly dominant species only when best > second.
    # Tied points (best == second) are excluded from all dominance regions.
    strictly_dominant_mask = valid_flat & (best_vals > second_vals + EPS)

    # Species index of the strictly dominant species at each grid point.
    # At tied / invalid points the argmax is meaningless; we set it to -1.
    dominant_idx = np.where(
        strictly_dominant_mask,
        np.argmax(y_flat, axis=1),
        -1
    )

    # ------------------------------------------------------------------
    # Identify all species that are strictly dominant at >= 1 grid point,
    # and count how many grid points each species dominates.
    # ------------------------------------------------------------------
    dom_species_indices = sorted(
        set(dominant_idx[strictly_dominant_mask].tolist())
    )
    k = len(dom_species_indices)   # number of distinct dominant species

    if k == 0:
        # Every valid grid point is tied — no strict dominance anywhere
        return empty

    # dominant_counts[i] = number of strictly dominant grid points for
    # dom_species_indices[i]
    dominant_counts = [
        int(np.sum(dominant_idx == s_idx))
        for s_idx in dom_species_indices
    ]

    # Maximum yield of each dominant species within its strict dominance region
    # (the best a species ever achieves when it is unambiguously winning)
    max_yields_in_region = []
    for s_idx in dom_species_indices:
        # Mask: grid points where this species is strictly dominant
        region_mask = dominant_idx == s_idx    # shape (n_grid,)
        # raw_flat contains original yield values (with NaN for failed points)
        yi_in_region = raw_flat[region_mask, s_idx]
        finite_yi    = yi_in_region[np.isfinite(yi_in_region)]
        max_yields_in_region.append(
            float(np.max(finite_yi)) if len(finite_yi) > 0 else np.nan
        )

    # ------------------------------------------------------------------
    # Switchable: at least 2 strictly dominant species
    # ------------------------------------------------------------------
    switchable = (k >= 2)

    # Build output strings for all dominant species
    dominant_species_str = '|'.join(species[i] for i in dom_species_indices)
    max_yields_str       = '|'.join(
        f"{v:.6f}" if np.isfinite(v) else 'nan'
        for v in max_yields_in_region
    )
    dominant_counts_str  = '|'.join(str(c) for c in dominant_counts)

    if not switchable:
        return {
            'dominant_species'   : dominant_species_str,
            'max_yields'         : max_yields_str,
            'dominant_counts'    : dominant_counts_str,
            'n_valid_points'     : n_valid,
            'n_grid_points'      : n_grid,
            'switchable'         : False,
            'high_yield_switchable': False,
            'conc1'              : '',
            'conc2'              : '',
            'switch_ratio1'      : np.nan,
            'switch_ratio2'      : np.nan,
            'switchability_degree': np.nan,
        }

    # ------------------------------------------------------------------
    # Identify S1 and S2: the two dominant species with the largest
    # maximum yields in their strict dominance regions.
    # Rank by max_yield descending; ties broken by species index (stable).
    # ------------------------------------------------------------------
    ranked = sorted(
        zip(max_yields_in_region, dom_species_indices),
        key=lambda x: (x[0] if np.isfinite(x[0]) else -np.inf),
        reverse=True
    )
    # ranked[0] = (max_yield_S1, s_idx_S1), ranked[1] = (max_yield_S2, s_idx_S2)
    max_yield_S1, idx_S1 = ranked[0]
    max_yield_S2, idx_S2 = ranked[1]

    # ------------------------------------------------------------------
    # high_yield_switchable: both S1 and S2 must reach >= 0.5
    # ------------------------------------------------------------------
    high_yield_switchable = (
        np.isfinite(max_yield_S1) and max_yield_S1 >= HIGH_YIELD_THRESHOLD and
        np.isfinite(max_yield_S2) and max_yield_S2 >= HIGH_YIELD_THRESHOLD
    )

    if not high_yield_switchable:
        return {
            'dominant_species'    : dominant_species_str,
            'max_yields'          : max_yields_str,
            'dominant_counts'     : dominant_counts_str,
            'n_valid_points'      : n_valid,
            'n_grid_points'       : n_grid,
            'switchable'          : True,
            'high_yield_switchable': False,
            'conc1'               : '',
            'conc2'               : '',
            'switch_ratio1'       : np.nan,
            'switch_ratio2'       : np.nan,
            'switchability_degree': np.nan,
        }

    # ------------------------------------------------------------------
    # Compute switch_ratio1 and switch_ratio2.
    #
    # switch_ratio1: over all grid points where yield_S1 >= 0.5,
    #   find max( yield_S1 / max(yield_S2, EPS) ).
    #
    # switch_ratio2: over all grid points where yield_S2 >= 0.5,
    #   find max( yield_S2 / max(yield_S1, EPS) ).
    #
    # We use raw_flat (original NaN-containing yields, not -inf substituted)
    # for the >= 0.5 threshold check, but treat NaN as 0 in the denominator.
    # ------------------------------------------------------------------

    # raw_flat columns for S1 and S2
    y_S1 = raw_flat[:, idx_S1]   # shape (n_grid,)
    y_S2 = raw_flat[:, idx_S2]

    # Replace NaN with 0 for ratio computation (NaN product = not produced)
    y_S1_safe = np.where(np.isfinite(y_S1), y_S1, 0.0)
    y_S2_safe = np.where(np.isfinite(y_S2), y_S2, 0.0)

    # Region for switch_ratio1: yield_S1 >= threshold
    region1_mask = np.isfinite(y_S1) & (y_S1 >= HIGH_YIELD_THRESHOLD)
    # Region for switch_ratio2: yield_S2 >= threshold
    region2_mask = np.isfinite(y_S2) & (y_S2 >= HIGH_YIELD_THRESHOLD)

    def make_conc_str(flat_idx):
        """
        Given a flat grid index, return '|'-separated reactant,concentration
        pairs, e.g. 's3|0.1|s4|0.5'.
        """
        # Recover the multi-dimensional grid index from the flat index
        grid_idx = np.unravel_index(flat_idx, grid_shape)
        parts = []
        for k, sp in enumerate(reactants):
            parts.append(sp)
            parts.append(f"{conc_grid[grid_idx[k]]:.4g}")
        return '|'.join(parts)

    # --- switch_ratio1 ---
    # region1_mask is guaranteed non-empty: max_yield_S1 >= 0.5 means S1
    # reaches the threshold somewhere, so at least one point satisfies it.
    ratios1      = y_S1_safe[region1_mask] / np.maximum(y_S2_safe[region1_mask], EPS)
    best1        = int(np.argmax(ratios1))
    switch_ratio1 = float(ratios1[best1])
    flat_idx1    = np.where(region1_mask)[0][best1]
    conc1_str    = make_conc_str(flat_idx1)

    # --- switch_ratio2 ---
    # region2_mask is guaranteed non-empty by the same argument as above.
    ratios2      = y_S2_safe[region2_mask] / np.maximum(y_S1_safe[region2_mask], EPS)
    best2        = int(np.argmax(ratios2))
    switch_ratio2 = float(ratios2[best2])
    flat_idx2    = np.where(region2_mask)[0][best2]
    conc2_str    = make_conc_str(flat_idx2)

    # ------------------------------------------------------------------
    # switchability_degree = sqrt(r1 * r2).
    # If either ratio <= 1, the yields are equal or inverted at the best
    # point — no strict selectivity — so degree is NaN.
    # By construction a ratio <= 1 means yield_S1 <= yield_S2 in the
    # region where S1 is supposed to dominate, which is a contradiction
    # unless all points in region1 are ties between S1 and S2.  Either
    # way there is no meaningful selectivity signal.
    # ------------------------------------------------------------------
    if switch_ratio1 > 1.0 + EPS and switch_ratio2 > 1.0 + EPS:
        switchability_degree = float(np.sqrt(switch_ratio1 * switch_ratio2))
    else:
        switchability_degree = np.nan

    return {
        'dominant_species'    : dominant_species_str,
        'max_yields'          : max_yields_str,
        'dominant_counts'     : dominant_counts_str,
        'n_valid_points'      : n_valid,
        'n_grid_points'       : n_grid,
        'switchable'          : True,
        'high_yield_switchable': True,
        'conc1'               : conc1_str,
        'conc2'               : conc2_str,
        'switch_ratio1'       : switch_ratio1,
        'switch_ratio2'       : switch_ratio2,
        'switchability_degree': switchability_degree,
    }


def _empty_result(n_grid):
    """Return a result dict for CRNs with no strict dominance anywhere."""
    return {
        'dominant_species'    : '',
        'max_yields'          : '',
        'dominant_counts'     : '',
        'n_valid_points'      : 0,
        'n_grid_points'       : n_grid,
        'switchable'          : False,
        'high_yield_switchable': False,
        'conc1'               : '',
        'conc2'               : '',
        'switch_ratio1'       : np.nan,
        'switch_ratio2'       : np.nan,
        'switchability_degree': np.nan,
    }



# =============================================================================
# Process one file pair
# =============================================================================

def process_file_pair(filebase, meta_path, ylds_path):
    """
    Load one meta/yields pair and compute switchability for every CRN.
    Returns a list of row dicts, or [] on error.
    """
    try:
        meta      = pd.read_parquet(meta_path).iloc[0]
        species   = list(meta['species'])
        conc_grid = bytes_to_array(meta['conc_grid'])
    except Exception as e:
        print(f"  ERROR reading meta {meta_path}: {e}", file=sys.stderr)
        return []

    try:
        ylds_df = pd.read_parquet(ylds_path)
    except Exception as e:
        print(f"  ERROR reading yields {ylds_path}: {e}", file=sys.stderr)
        return []

    rows = []
    for crn_index, row in ylds_df.iterrows():
        reactants = list(row['reactants'])
        try:
            yield_arr = bytes_to_array(row['yields'])
        except Exception as e:
            print(f"  ERROR deserialising row {crn_index} in {ylds_path}: {e}",
                  file=sys.stderr)
            continue

        sw = crn_switchability(yield_arr, species, reactants, conc_grid)

        rows.append({
            'filebase'            : filebase,
            'crn_index'           : crn_index,
            'reactants'           : '|'.join(reactants),
            'dominant_species'    : sw['dominant_species'],
            'max_yields'          : sw['max_yields'],
            'dominant_counts'     : sw['dominant_counts'],
            'n_valid_points'      : sw['n_valid_points'],
            'n_grid_points'       : sw['n_grid_points'],
            'switchable'          : sw['switchable'],
            'high_yield_switchable': sw['high_yield_switchable'],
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
        description='Batch switchability analysis with geometric-mean degree.'
    )
    parser.add_argument('folder',     type=str,
                        help='Directory containing meta and yields parquet pairs.')
    parser.add_argument('output_csv', type=str,
                        help='Output CSV path.')
    parser.add_argument('--suffix_meta', type=str, default='_meta.parquet')
    parser.add_argument('--suffix_ylds', type=str, default='_ylds.parquet')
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

    col_order = [
        'filebase', 'crn_index', 'reactants',
        'dominant_species', 'max_yields', 'dominant_counts',
        'n_valid_points', 'n_grid_points',
        'switchable', 'high_yield_switchable',
        'conc1', 'conc2',
        'switch_ratio1', 'switch_ratio2', 'switchability_degree',
    ]

    # Write header using the csv module with minimal quoting so the file
    # is clean and readable.  Internal multi-value fields use '|' so no
    # field contains a comma, making quoting irrelevant for them.
    with open(args.output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(col_order)

    total_crns        = 0
    total_switchable  = 0
    total_hiy_sw      = 0

    for meta_filename in meta_files:
        filebase  = meta_filename[: -len(args.suffix_meta)]
        meta_path = os.path.join(args.folder, meta_filename)
        ylds_path = os.path.join(args.folder, filebase + args.suffix_ylds)

        if not os.path.exists(ylds_path):
            print(f"  SKIP {filebase}: no matching yields file", flush=True)
            continue

        print(f"  Processing {filebase} ...", flush=True)

        rows = process_file_pair(filebase, meta_path, ylds_path)
        if not rows:
            continue

        chunk_df = pd.DataFrame(rows)[col_order]
        # No internal commas in any field (multi-value fields use '|'),
        # so plain csv writing is safe and unambiguous.
        chunk_df.to_csv(args.output_csv, mode='a', header=False,
                        index=False, float_format='%.6f')

        n_sw     = int(chunk_df['switchable'].sum())
        n_hiy_sw = int(chunk_df['high_yield_switchable'].sum())
        total_crns       += len(rows)
        total_switchable += n_sw
        total_hiy_sw     += n_hiy_sw
        print(f"    {len(rows)} CRNs | {n_sw} switchable | "
              f"{n_hiy_sw} high_yield_switchable", flush=True)

    print(f"\nTotal CRNs             : {total_crns}", flush=True)
    print(f"Total switchable        : {total_switchable}", flush=True)
    print(f"Total high_yield_sw     : {total_hiy_sw}", flush=True)
    print(f"Output                  : {args.output_csv}", flush=True)


if __name__ == '__main__':
    main()
