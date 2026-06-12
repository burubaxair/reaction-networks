"""
Per-filebase switchability fraction statistics from batch_switchability3.py output.

Fractions are computed relative to CRNs with n_valid_points > 0 only.
CRNs with n_valid_points == 0 produced no useful products from any initial
condition and are excluded from all fractions — they are uninformative for
switchability analysis.

Network properties (n_species, n_reactions) are joined from a separate CSV.

Output CSV columns
------------------
    filebase              : network identifier
    n_species             : number of species (from graph props file)
    n_reactions           : number of reactions (from graph props file)
    n_crns_total          : total CRN records for this filebase in switch.csv
    n_crns_valid          : CRNs with n_valid_points > 0
                            (denominator for all fractions)
    n_switchable          : switchable CRNs among valid
    n_high_yield_sw       : high_yield_switchable CRNs among valid
    frac_switchable       : n_switchable / n_crns_valid
    frac_high_yield_sw    : n_high_yield_sw / n_crns_valid

Usage
-----
    python filebase_switch_stats.py <switch_csv> <graph_props_csv> <output_csv>

Arguments
---------
    switch_csv       : CSV from batch_switchability3.py with columns including
                       filebase, n_valid_points, switchable,
                       high_yield_switchable
    graph_props_csv  : CSV with columns basename, n_species, n_reactions
                       (output of batch_stats.py or similar)
    output_csv       : output CSV path
"""

import sys
import argparse
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description='Per-filebase switchability fractions from '
                    'batch_switchability3.py output, joined with '
                    'network graph properties.'
    )
    parser.add_argument('switch_csv',
                        type=str,
                        help='CSV from batch_switchability3.py.')
    parser.add_argument('graph_props_csv',
                        type=str,
                        help='CSV with columns basename, n_species, '
                             'n_reactions.')
    parser.add_argument('output_csv',
                        type=str,
                        help='Output CSV path.')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load switchability CSV
    # -------------------------------------------------------------------------
    sw = pd.read_csv(args.switch_csv)
    print(f"Loaded {len(sw)} rows from {args.switch_csv}", flush=True)

    # Ensure boolean columns are actual booleans, not strings.
    # pd.read_csv reads 'True'/'False' as strings in some versions.
    for col in ('switchable', 'high_yield_switchable'):
        if sw[col].dtype == object:
            sw[col] = sw[col].map({'True': True, 'False': False,
                                   True: True, False: False})

    # -------------------------------------------------------------------------
    # Count total CRNs per filebase before filtering, so we can report it
    # -------------------------------------------------------------------------
    total_counts = sw.groupby('filebase').size().rename('n_crns_total')

    # -------------------------------------------------------------------------
    # Filter to CRNs with n_valid_points > 0.
    # CRNs with n_valid_points == 0 had no producible species from any
    # initial condition — they carry no information about switchability
    # and must not inflate the denominator.
    # -------------------------------------------------------------------------
    sw_valid = sw[sw['n_valid_points'] > 0].copy()
    print(f"Rows with n_valid_points > 0: {len(sw_valid)} "
          f"({len(sw) - len(sw_valid)} excluded)", flush=True)

    # -------------------------------------------------------------------------
    # Aggregate per filebase over the valid subset
    # -------------------------------------------------------------------------
    agg = sw_valid.groupby('filebase').agg(
        n_crns_valid    = ('n_valid_points',       'count'),
        n_switchable    = ('switchable',            'sum'),
        n_high_yield_sw = ('high_yield_switchable', 'sum'),
    )

    # Compute fractions.  n_crns_valid is guaranteed > 0 here because the
    # group exists only when at least one valid row is present.
    agg['frac_switchable']    = agg['n_switchable']    / agg['n_crns_valid']
    agg['frac_high_yield_sw'] = agg['n_high_yield_sw'] / agg['n_crns_valid']

    # Join total counts (includes invalid CRNs)
    agg = agg.join(total_counts)

    # -------------------------------------------------------------------------
    # Load graph properties and join on filebase.
    # The graph props file uses the column name 'basename' which matches
    # 'filebase' in the switch CSV.
    # -------------------------------------------------------------------------
    gp = pd.read_csv(args.graph_props_csv)
    print(f"Loaded {len(gp)} rows from {args.graph_props_csv}", flush=True)

    # Keep only the columns we need and rename 'basename' -> 'filebase'
    # so the join key matches
    gp = gp[['basename', 'n_species', 'n_reactions']].rename(
        columns={'basename': 'filebase'}
    )

    # Left join: keep all filebases present in switch CSV even if graph props
    # file does not have an entry for them (n_species/n_reactions will be NaN)
    agg = agg.reset_index().merge(gp, on='filebase', how='left')

    # -------------------------------------------------------------------------
    # Final column order
    # -------------------------------------------------------------------------
    col_order = [
        'filebase',
        'n_species',
        'n_reactions',
        'n_crns_total',
        'n_crns_valid',
        'n_switchable',
        'n_high_yield_sw',
        'frac_switchable',
        'frac_high_yield_sw',
    ]
    out = agg[col_order].sort_values('filebase').reset_index(drop=True)
    out.to_csv(args.output_csv, index=False, float_format='%.6f')

    # -------------------------------------------------------------------------
    # Terminal summary
    # -------------------------------------------------------------------------
    n_fb = len(out)
    total_valid = int(out['n_crns_valid'].sum())
    total_sw    = int(out['n_switchable'].sum())
    total_hysw  = int(out['n_high_yield_sw'].sum())

    print(f"\nFilebases processed      : {n_fb}", flush=True)
    print(f"Total valid CRNs         : {total_valid}", flush=True)
    print(f"Total switchable         : {total_sw}  "
          f"({100*total_sw/total_valid:.2f}%)" if total_valid > 0
          else "Total switchable         : 0", flush=True)
    print(f"Total high_yield_sw      : {total_hysw}  "
          f"({100*total_hysw/total_valid:.2f}%)" if total_valid > 0
          else "Total high_yield_sw      : 0", flush=True)
    print(f"Output written to        : {args.output_csv}", flush=True)


if __name__ == '__main__':
    main()
