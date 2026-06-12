"""
Compute switchability summary for all CRN records in a yields parquet file.

For each CRN record, determines:
  - Maximum yield across all species and all grid points
  - Whether the CRN is switchable (dominant product changes across grid points)
  - Number of distinct dominant products

Output CSV columns
------------------
    crn_index               : 0-based row index in the yields file
    reactants               : comma-separated reactant species names
    max_yield               : maximum finite yield across all species and
                              all grid points for this CRN
    switchable              : True / False
    n_dominant_species      : number of distinct dominant products seen
                              across all valid grid points
                              (1 = not switchable, >1 = switchable)
    n_valid_points          : grid points where at least one species is
                              producible (yield > 0 and finite)
    n_grid_points           : total grid points (num_c ^ n_reactants)

Dominant product definition
---------------------------
At each grid point the dominant product is the species with the highest
yield among those with yield > 0 and finite yield.
Grid points where no species is producible are excluded from switchability.

Usage
-----
    python switchability_summary.py [-h] meta_file ylds_file output_csv

Arguments
---------
    meta_file  : path to the *_meta.parquet file
    ylds_file  : path to the yields .parquet file
    output_csv : path for the output CSV file
"""

import io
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
# Per-CRN switchability computation
# =============================================================================

def crn_switchability(yield_arr, species):
    """
    Compute switchability statistics for one CRN.

    Parameters
    ----------
    yield_arr : np.ndarray, shape (num_c,)*n_reactants + (n_species,)
    species   : list of str

    Returns
    -------
    dict with keys:
        max_yield          : float   max finite positive yield seen anywhere
        switchable         : bool
        n_dominant_species : int     distinct dominant products across grid
        n_valid_points     : int     grid points with at least one product
        n_grid_points      : int     total grid points
    """
    n_species  = len(species)
    grid_shape = yield_arr.shape[:-1]
    n_grid     = int(np.prod(grid_shape))

    # ------------------------------------------------------------------
    # Max yield: maximum finite positive value in the entire array.
    # We ignore NaN (no product) and non-positive values.
    # ------------------------------------------------------------------
    finite_positive = yield_arr[np.isfinite(yield_arr) & (yield_arr > 0)]
    max_yield = float(np.max(finite_positive)) if len(finite_positive) > 0 \
                else np.nan

    # ------------------------------------------------------------------
    # Dominant product at each grid point.
    # Replace NaN and non-positive yields with -inf so argmax never
    # picks them.  A grid point is valid if at least one species
    # remains above -inf after the replacement.
    # ------------------------------------------------------------------
    y = yield_arr.copy()
    y[~np.isfinite(y)] = -np.inf
    y[y <= 0]          = -np.inf

    # valid_mask: True where at least one species has a positive finite yield
    valid_mask = np.any(y > -np.inf, axis=-1)   # shape: grid_shape
    n_valid    = int(np.sum(valid_mask))

    if n_valid == 0:
        return {
            'max_yield'         : max_yield,
            'switchable'        : False,
            'n_dominant_species': 0,
            'n_valid_points'    : 0,
            'n_grid_points'     : n_grid,
        }

    # argmax over species axis gives dominant species index at each grid point
    dominant   = np.argmax(y, axis=-1)           # shape: grid_shape

    # Collect dominant indices only at valid grid points
    dominant_at_valid = dominant[valid_mask]      # 1-D array

    # Count distinct dominant species
    unique_dominant    = set(dominant_at_valid.tolist())
    n_dominant_species = len(unique_dominant)
    switchable         = n_dominant_species > 1

    return {
        'max_yield'         : max_yield,
        'switchable'        : switchable,
        'n_dominant_species': n_dominant_species,
        'n_valid_points'    : n_valid,
        'n_grid_points'     : n_grid,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Switchability summary for all CRNs in a yields parquet file.'
    )
    parser.add_argument('meta_file',  type=str,
                        help='Path to the *_meta.parquet file.')
    parser.add_argument('ylds_file',  type=str,
                        help='Path to the yields .parquet file.')
    parser.add_argument('output_csv', type=str,
                        help='Output path for the CSV file.')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load metadata
    # -------------------------------------------------------------------------
    meta    = pd.read_parquet(args.meta_file).iloc[0]
    species = list(meta['species'])

    # -------------------------------------------------------------------------
    # Load yields
    # -------------------------------------------------------------------------
    ylds_df = pd.read_parquet(args.ylds_file)
    n_crns  = len(ylds_df)
    print(f"Species: {species}", flush=True)
    print(f"Total CRN records: {n_crns}", flush=True)

    if n_crns == 0:
        print("No records — nothing to compute.", flush=True)
        sys.exit(0)

    # -------------------------------------------------------------------------
    # Process every CRN
    # -------------------------------------------------------------------------
    rows = []

    for crn_index, row in ylds_df.iterrows():

        reactants_str = ','.join(list(row['reactants']))
        yield_arr     = bytes_to_array(row['yields'])

        sw = crn_switchability(yield_arr, species)

        rows.append({
            'crn_index'         : crn_index,
            'reactants'         : reactants_str,
            'max_yield'         : sw['max_yield'],
            'switchable'        : sw['switchable'],
            'n_dominant_species': sw['n_dominant_species'],
            'n_valid_points'    : sw['n_valid_points'],
            'n_grid_points'     : sw['n_grid_points'],
        })

    # -------------------------------------------------------------------------
    # Write CSV
    # -------------------------------------------------------------------------
    out_df = pd.DataFrame(rows)

    col_order = [
        'crn_index',
        'reactants',
        'max_yield',
        'switchable',
        'n_dominant_species',
        'n_valid_points',
        'n_grid_points',
    ]
    out_df = out_df[col_order]
    out_df.to_csv(args.output_csv, index=False, float_format='%.6f')

    # -------------------------------------------------------------------------
    # Print brief summary to terminal
    # -------------------------------------------------------------------------
    n_switchable = int(out_df['switchable'].sum())
    n_valid_crns = int((out_df['n_valid_points'] > 0).sum())
    print(f"CRNs with at least one producible species : {n_valid_crns} / {n_crns}")
    print(f"Switchable CRNs                           : "
          f"{n_switchable} / {n_valid_crns}  "
          f"({100*n_switchable/n_valid_crns:.1f}%)"
          if n_valid_crns > 0 else "Switchable CRNs: 0 / 0")
    if n_switchable > 0:
        print(f"Distribution of n_dominant_species among switchable CRNs:")
        vc = out_df[out_df['switchable']]['n_dominant_species'].value_counts().sort_index()
        for k, v in vc.items():
            print(f"  {k} dominant products : {v} CRNs")
    print(f"\nOutput written to {args.output_csv}", flush=True)


if __name__ == '__main__':
    main()
