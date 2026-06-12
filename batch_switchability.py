"""
Batch switchability summary for all meta/yields Parquet file pairs in a folder.

Writes one CSV row per CRN record across all files.

Output CSV columns
------------------
    filebase            : base name of the file pair (without _meta/_yields suffix)
    crn_index           : 0-based row index within the yields file
    reactants           : comma-separated reactant species names
    dominant_species    : comma-separated names of species that are ever dominant
                          (n=1 -> not switchable, n>1 -> switchable)
    max_yields          : comma-separated max yield of each dominant species
                          (same order as dominant_species), i.e. the highest
                          yield that species achieves across all its dominant
                          grid points
    best_max_yield      : max(max_yields) — the single highest yield achieved
                          by any dominant product anywhere in this CRN
    n_valid_points      : grid points where at least one species is producible
    n_grid_points       : total grid points (num_c ^ n_reactants)
    switch_degree       : degree of switchability (see below); NaN if
                          n_dominant_species <= 1 or no valid pairs
    switch_matrix       : the full pairwise dominance matrix as a
                          semicolon-separated string of comma-separated rows,
                          e.g. "1.0,3.2;0.8,1.0" for a 2x2 matrix.
                          NaN if not switchable.

Degree of switchability
-----------------------
For dominant products [p0, p1, ..., p_{k-1}] build a k×k matrix M where:

    M[i, j] = max over grid points where pi is dominant of  yi / max(yj, eps)

The diagonal M[i,i] = 1 by definition (ratio of a yield to itself).
Each off-diagonal M[i,j] answers: "in pi's region of dominance, how much
better is pi than pj at best?"

The degree of switchability is the geometric mean of all k*(k-1) off-diagonal
entries of M.  This equals your formula exactly for k=2 and generalises
naturally to k>2.

For k=2:  switch_degree = sqrt(M[0,1] * M[1,0])
For k=3:  switch_degree = (M[0,1]*M[0,2]*M[1,0]*M[1,2]*M[2,0]*M[2,1])^(1/6)

Usage
-----
    python batch_switchability.py <folder> <output_csv>
                                  [--suffix_meta _meta.parquet]
                                  [--suffix_ylds _ylds.parquet]

Arguments
---------
    folder      : directory containing *_meta.parquet and *_yields.parquet files
    output_csv  : path for the output CSV file
"""

import io
import os
import sys
import argparse

import numpy as np
import pandas as pd


# =============================================================================
# Array deserialisation
# =============================================================================

def bytes_to_array(b):
    """Deserialise a numpy array stored as np.savez_compressed bytes."""
    return np.load(io.BytesIO(b))['arr']


# =============================================================================
# Core per-CRN computation
# =============================================================================

def crn_switchability(yield_arr, species, eps=1e-8):
    """
    Compute the full switchability summary for one CRN.

    Parameters
    ----------
    yield_arr : np.ndarray, shape (num_c,)*n_reactants + (n_species,)
    species   : list of str
    eps       : float, floor for denominator in ratios (avoids division by zero)

    Returns
    -------
    dict with all output fields for this CRN.
    """
    grid_shape = yield_arr.shape[:-1]
    n_grid     = int(np.prod(grid_shape))

    # ------------------------------------------------------------------
    # Replace NaN and non-positive yields with -inf so argmax and
    # comparisons work correctly across the whole array at once.
    # ------------------------------------------------------------------
    y = yield_arr.copy()
    y[~np.isfinite(y)] = -np.inf
    y[y <= 0]          = -np.inf

    # valid_mask: grid points where at least one species is producible
    valid_mask = np.any(y > -np.inf, axis=-1)   # shape: grid_shape
    n_valid    = int(np.sum(valid_mask))

    if n_valid == 0:
        return _empty_result(n_grid)

    # dominant[i,j,...] = species index of dominant product at that grid point
    # (-1 where no valid product exists, set after argmax)
    dominant = np.argmax(y, axis=-1)             # shape: grid_shape
    dominant = np.where(valid_mask, dominant, -1)

    # Indices of distinct dominant species (sorted for deterministic output)
    dom_indices = sorted(set(dominant[valid_mask].tolist()))
    k = len(dom_indices)   # number of distinct dominant products

    # ------------------------------------------------------------------
    # Max yield of each dominant species (highest yield it achieves
    # anywhere across all grid points, not just its dominant region).
    # We use the original yield_arr (with NaN) for this.
    # ------------------------------------------------------------------
    max_yields_per_dom = []
    for s_idx in dom_indices:
        sp_yields = yield_arr[..., s_idx]   # shape: grid_shape
        finite_pos = sp_yields[np.isfinite(sp_yields) & (sp_yields > 0)]
        max_yields_per_dom.append(
            float(np.max(finite_pos)) if len(finite_pos) > 0 else np.nan
        )

    best_max_yield = float(np.nanmax(max_yields_per_dom)) \
                     if any(np.isfinite(v) for v in max_yields_per_dom) \
                     else np.nan

    dominant_species_names = [species[i] for i in dom_indices]
    max_yields_str = ','.join(f"{v:.6f}" for v in max_yields_per_dom)
    dominant_str   = ','.join(dominant_species_names)

    if k <= 1:
        # Not switchable — single dominant species gets all valid points
        single_count = str(n_valid) if k == 1 else ''
        return {
            'dominant_species': dominant_str,
            'max_yields'      : max_yields_str,
            'dominant_counts' : single_count,
            'best_max_yield'  : best_max_yield,
            'n_valid_points'  : n_valid,
            'n_grid_points'   : n_grid,
            'switch_degree'   : np.nan,
            'switch_matrix'   : 'nan',
        }

    # ------------------------------------------------------------------
    # Build the pairwise dominance matrix M (k x k).
    #
    # M[i, j] = max over grid points where dom_indices[i] is dominant
    #           of  y[dom_indices[i]] / max(y[dom_indices[j]], eps)
    #
    # We work entirely with numpy arrays to avoid Python loops over
    # grid points.
    #
    # Steps:
    #   1. Extract the yield vectors for all dominant species as a
    #      2-D array: dom_yields[s, flat_grid] for s in dom_indices.
    #   2. For each dominant species i, build the boolean mask of grid
    #      points where i is dominant.
    #   3. For each (i, j) pair compute the max ratio over i's mask.
    # ------------------------------------------------------------------

    # Flatten grid axes for easier indexing: shape (n_grid, n_species)
    y_flat          = y.ravel().reshape(n_grid, -1)          # -inf for invalids
    yield_flat      = yield_arr.ravel().reshape(n_grid, -1)  # original with NaN
    dominant_flat   = dominant.ravel()                        # shape (n_grid,)
    valid_flat      = valid_mask.ravel()                      # shape (n_grid,)

    # Extract yields for dominant species only: shape (n_grid, k)
    dom_yield_flat  = yield_flat[:, dom_indices]   # may contain NaN

    # Replace NaN/non-positive with 0 for ratio computation
    # (we use eps as the floor in denominators, so 0 in numerator gives 0)
    dom_yield_safe  = np.where(
        np.isfinite(dom_yield_flat) & (dom_yield_flat > 0),
        dom_yield_flat, 0.0
    )

    M = np.ones((k, k), dtype=np.float64)   # diagonal = 1

    for i in range(k):
        # Mask of grid points where species dom_indices[i] is dominant
        mask_i = valid_flat & (dominant_flat == dom_indices[i])  # shape (n_grid,)
        if not np.any(mask_i):
            # This dominant species has no valid dominant grid points
            # (can happen if all its grid points were filtered as invalid)
            M[i, :] = np.nan
            continue

        yi_in_region = dom_yield_safe[mask_i, i]   # shape (n_points_i,)

        for j in range(k):
            if i == j:
                continue   # diagonal stays 1

            yj_in_region = dom_yield_safe[mask_i, j]   # shape (n_points_i,)

            # Ratio yi / max(yj, eps) at each grid point in i's region
            ratios = yi_in_region / np.maximum(yj_in_region, eps)

            # M[i,j] = max ratio in i's dominant region
            M[i, j] = float(np.max(ratios)) if len(ratios) > 0 else np.nan

    # ------------------------------------------------------------------
    # Degree of switchability: geometric mean of all k*(k-1) off-diagonal
    # entries of M.
    # ------------------------------------------------------------------
    off_diag = []
    for i in range(k):
        for j in range(k):
            if i != j:
                off_diag.append(M[i, j])

    off_diag_arr = np.array(off_diag, dtype=np.float64)
    valid_off    = off_diag_arr[np.isfinite(off_diag_arr) & (off_diag_arr > 0)]

    if len(valid_off) > 0:
        # Geometric mean = exp(mean(log(values)))
        switch_degree = float(np.exp(np.mean(np.log(valid_off))))
    else:
        switch_degree = np.nan

    # ------------------------------------------------------------------
    # Serialise the matrix as "r00,r01;r10,r11" (rows separated by ';')
    # ------------------------------------------------------------------
    switch_matrix = ';'.join(
        ','.join(f"{M[i, j]:.6f}" for j in range(k))
        for i in range(k)
    )

    # dominant_counts: how many grid points each dominant species won,
    # serialised as comma-separated integers in the same order as
    # dominant_species / max_yields so all three parallel strings align.
    dominant_counts_str = ','.join(
        str(int(np.sum(dominant_flat[valid_flat] == dom_indices[i])))
        for i in range(k)
    )

    return {
        'dominant_species': dominant_str,
        'max_yields'      : max_yields_str,
        'dominant_counts' : dominant_counts_str,
        'best_max_yield'  : best_max_yield,
        'n_valid_points'  : n_valid,
        'n_grid_points'   : n_grid,
        'switch_degree'   : switch_degree,
        'switch_matrix'   : switch_matrix,
    }


def _empty_result(n_grid):
    """Return a result dict for CRNs with no valid grid points."""
    return {
        'dominant_species': '',
        'max_yields'      : '',
        'dominant_counts' : '',
        'best_max_yield'  : np.nan,
        'n_valid_points'  : 0,
        'n_grid_points'   : n_grid,
        'switch_degree'   : np.nan,
        'switch_matrix'   : 'nan',
    }


# =============================================================================
# Process one file pair
# =============================================================================

def process_file_pair(filebase, meta_path, ylds_path):
    """
    Process one meta/yields pair.
    Returns a list of row dicts (one per CRN), or empty list on error.
    """
    try:
        meta    = pd.read_parquet(meta_path).iloc[0]
        species = list(meta['species'])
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
        reactants_str = ','.join(list(row['reactants']))
        try:
            yield_arr = bytes_to_array(row['yields'])
        except Exception as e:
            print(f"  ERROR deserialising yields row {crn_index} in "
                  f"{ylds_path}: {e}", file=sys.stderr)
            continue

        sw = crn_switchability(yield_arr, species)

        rows.append({
            'filebase'        : filebase,
            'crn_index'       : crn_index,
            'reactants'       : reactants_str,
            'dominant_species': sw['dominant_species'],
            'max_yields'      : sw['max_yields'],
            'dominant_counts' : sw['dominant_counts'],
            'best_max_yield'  : sw['best_max_yield'],
            'n_valid_points'  : sw['n_valid_points'],
            'n_grid_points'   : sw['n_grid_points'],
            'switch_degree'   : sw['switch_degree'],
            'switch_matrix'   : sw['switch_matrix'],
        })

    return rows


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Batch switchability summary for all meta/yields '
                    'Parquet pairs in a folder.'
    )
    parser.add_argument('folder',     type=str,
                        help='Directory containing the Parquet file pairs.')
    parser.add_argument('output_csv', type=str,
                        help='Path for the output CSV file.')
    parser.add_argument('--suffix_meta', type=str, default='_meta.parquet',
                        help='Suffix identifying metadata files '
                             '(default: _meta.parquet).')
    parser.add_argument('--suffix_ylds', type=str, default='_ylds.parquet',
                        help='Suffix identifying ylds files '
                             '(default: _yields.parquet).')
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        raise NotADirectoryError(f"Folder not found: {args.folder}")

    # Discover meta files and pair with yields files
    all_files  = os.listdir(args.folder)
    meta_files = sorted(f for f in all_files if f.endswith(args.suffix_meta))

    if not meta_files:
        print(f"No files ending with '{args.suffix_meta}' found in "
              f"{args.folder}", file=sys.stderr)
        sys.exit(1)

    # print(f"Found {len(meta_files)} meta file(s) in {args.folder}", flush=True)

    col_order = [
        'filebase', 'crn_index', 'reactants',
        'dominant_species', 'max_yields', 'dominant_counts',
        'best_max_yield', 'n_valid_points', 'n_grid_points',
        'switch_degree', 'switch_matrix',
    ]

    # Write header immediately so the file exists even if processing is
    # interrupted; subsequent chunks are appended.
    with open(args.output_csv, 'w') as f:
        f.write(','.join(col_order) + '\n')

    total_crns      = 0
    total_switchable = 0

    for meta_filename in meta_files:
        filebase  = meta_filename[: -len(args.suffix_meta)]
        meta_path = os.path.join(args.folder, meta_filename)
        ylds_path = os.path.join(args.folder, filebase + args.suffix_ylds)

        if not os.path.exists(ylds_path):
            print(f"  SKIP {filebase}: no matching yields file", flush=True)
            continue

        # print(f"  Processing {filebase} ...", flush=True)

        rows = process_file_pair(filebase, meta_path, ylds_path)
        if not rows:
            continue

        chunk_df = pd.DataFrame(rows)[col_order]

        # Append to CSV without header (header already written)
        chunk_df.to_csv(args.output_csv, mode='a', header=False,
                        index=False, float_format='%.6f')

        n_sw = int((chunk_df['switch_degree'].notna()).sum())
        total_crns      += len(rows)
        total_switchable += n_sw
        # print(f"    {len(rows)} CRNs, {n_sw} switchable", flush=True)

    # print(f"\nTotal CRNs written : {total_crns}", flush=True)
    # print(f"Total switchable   : {total_switchable}", flush=True)
    # print(f"Output             : {args.output_csv}", flush=True)


if __name__ == '__main__':
    main()
