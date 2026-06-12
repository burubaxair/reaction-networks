"""
Detect CRN records with yields > 1 or other anomalies in a yields parquet file.

Yields are defined as (final - init) / max_theoretical_delta.
They must satisfy:
  - yield <= 1.0  (cannot exceed theoretical maximum)
  - yield can be negative (species consumed beyond initial amount)
  - NaN is valid (species not producible or integration failed)

Any finite yield > 1.0 indicates either:
  a) A bug in compute_max_product (LP returned too small a max_delta)
  b) A numerical issue in the ODE integration (final concentration
     exceeds what stoichiometry permits — conservation law violated)
  c) An alignment error between the stoichiometric matrix N used for
     the LP and the actual network used for ODE integration

This script scans every CRN record and every grid point, reports all
anomalies, and writes a CSV with one row per problematic (crn, grid_point,
species) triple.

Output CSV columns
------------------
    crn_index       : row index in the yields file
    reactants       : comma-separated reactant species names
    grid_point      : comma-separated reactant,concentration pairs
                      e.g. "s1,0.3,s2,0.5"
    species         : name of the species with the anomalous yield
    yield_value     : the actual yield value
    problem         : description of the problem

Usage
-----
    python check_yields.py [-h] [--threshold THRESHOLD] [--verbose]
                           meta_file ylds_file output_csv

Arguments
---------
    meta_file       : path to the *_meta.parquet file
    ylds_file       : path to the yields .parquet file
    output_csv      : path for the output CSV listing anomalies
    --threshold T   : yield values above this are flagged (default 1.0)
    --verbose       : print each anomaly to the terminal as it is found
"""

import io
import sys
import argparse
import itertools

import numpy as np
import pandas as pd


def bytes_to_array(b):
    return np.load(io.BytesIO(b))['arr']


def main():
    parser = argparse.ArgumentParser(
        description='Detect anomalous yields (> threshold or non-finite) '
                    'in a yields parquet file.'
    )
    parser.add_argument('meta_file',   type=str,
                        help='Path to the *_meta.parquet file.')
    parser.add_argument('ylds_file',   type=str,
                        help='Path to the yields .parquet file.')
    parser.add_argument('output_csv',  type=str,
                        help='Output CSV path for anomaly report.')
    parser.add_argument('--threshold', type=float, default=1.0,
                        help='Flag yields strictly above this value '
                             '(default: 1.0).')
    parser.add_argument('--verbose',   action='store_true',
                        help='Print each anomaly to the terminal.')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load metadata
    # -------------------------------------------------------------------------
    meta      = pd.read_parquet(args.meta_file).iloc[0]
    species   = list(meta['species'])
    conc_grid = bytes_to_array(meta['conc_grid'])
    num_c     = len(conc_grid)
    n_species = len(species)

    print(f"Species   : {species}", flush=True)
    print(f"Conc grid : {conc_grid}", flush=True)

    # -------------------------------------------------------------------------
    # Load yields
    # -------------------------------------------------------------------------
    ylds_df = pd.read_parquet(args.ylds_file)
    n_crns  = len(ylds_df)
    print(f"Total CRN records : {n_crns}", flush=True)
    print(f"Anomaly threshold : yield > {args.threshold}", flush=True)

    # -------------------------------------------------------------------------
    # Scan every CRN record
    # -------------------------------------------------------------------------
    anomaly_rows = []
    n_checked    = 0    # total finite yield values examined
    n_anomalies  = 0    # total anomalous values found

    for crn_index, row in ylds_df.iterrows():
        reactants   = list(row['reactants'])
        n_reactants = len(reactants)
        yield_arr   = bytes_to_array(row['yields'])
        # shape: (num_c,)*n_reactants + (n_species,)

        # ------------------------------------------------------------------
        # Vectorised scan: find all positions where yield is finite and
        # exceeds the threshold.  We also flag +inf (LP was unbounded,
        # should have been stored as NaN but wasn't) and -inf (should
        # never appear).
        # ------------------------------------------------------------------
        finite_mask    = np.isfinite(yield_arr)
        above_thresh   = finite_mask & (yield_arr > args.threshold)
        neg_inf_mask   = yield_arr == -np.inf
        pos_inf_mask   = yield_arr == np.inf

        n_checked += int(np.sum(finite_mask))

        # Collect all anomalous positions
        # np.argwhere returns an array of index tuples
        problem_positions = np.argwhere(above_thresh | neg_inf_mask | pos_inf_mask)

        if len(problem_positions) == 0:
            continue

        # ------------------------------------------------------------------
        # For each anomalous position, build a human-readable row
        # ------------------------------------------------------------------
        for pos in problem_positions:
            # pos is a 1-D array of length n_reactants + 1
            # first n_reactants entries are grid indices, last is species index
            grid_indices = tuple(pos[:-1].tolist())
            s_idx        = int(pos[-1])
            yield_val    = float(yield_arr[grid_indices + (s_idx,)])

            # Build "s1,0.3,s2,0.5" string for this grid point
            grid_str = ','.join(
                f"{reactants[k]},{conc_grid[grid_indices[k]]:.4g}"
                for k in range(n_reactants)
            )

            # Classify the problem
            if yield_val == np.inf:
                problem = 'inf (LP was unbounded, should be NaN)'
            elif yield_val == -np.inf:
                problem = '-inf (should never occur)'
            else:
                problem = f'yield {yield_val:.6f} > threshold {args.threshold}'

            anomaly_rows.append({
                'crn_index'  : crn_index,
                'reactants'  : ','.join(reactants),
                'grid_point' : grid_str,
                'species'    : species[s_idx],
                'yield_value': yield_val,
                'problem'    : problem,
            })
            n_anomalies += 1

            if args.verbose:
                print(f"  CRN {crn_index}  grid=({grid_str})  "
                      f"species={species[s_idx]}  "
                      f"yield={yield_val:.6f}  [{problem}]",
                      flush=True)

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print(f"\nTotal finite yield values checked : {n_checked}", flush=True)
    print(f"Anomalies found                   : {n_anomalies}", flush=True)

    if n_anomalies > 0:
        anom_df = pd.DataFrame(anomaly_rows)

        # Per-species breakdown
        print("\nAnomalies per species:")
        print(anom_df['species'].value_counts().to_string())

        # Per-problem-type breakdown
        print("\nAnomaly types:")
        # Summarise: how many are slightly above 1, how many are far above 1
        if 'yield_value' in anom_df.columns:
            fin = anom_df[np.isfinite(anom_df['yield_value'])]['yield_value']
            if len(fin) > 0:
                print(f"  Finite yield > {args.threshold}:")
                print(f"    count  : {len(fin)}")
                print(f"    min    : {fin.min():.6f}")
                print(f"    max    : {fin.max():.6f}")
                print(f"    mean   : {fin.mean():.6f}")
                print(f"    > 1.01 : {(fin > 1.01).sum()}")
                print(f"    > 1.1  : {(fin > 1.1).sum()}")
                print(f"    > 2.0  : {(fin > 2.0).sum()}")

        # Write CSV
        col_order = ['crn_index', 'reactants', 'grid_point',
                     'species', 'yield_value', 'problem']
        anom_df[col_order].to_csv(args.output_csv, index=False,
                                  float_format='%.8f')
        print(f"\nAnomaly report written to {args.output_csv}", flush=True)
    else:
        print(f"No anomalies found — all yields are <= {args.threshold} "
              f"or NaN.", flush=True)
        # Write empty CSV with correct headers so downstream scripts
        # can read it without errors
        pd.DataFrame(columns=['crn_index', 'reactants', 'grid_point',
                               'species', 'yield_value', 'problem']
                     ).to_csv(args.output_csv, index=False)


if __name__ == '__main__':
    main()
