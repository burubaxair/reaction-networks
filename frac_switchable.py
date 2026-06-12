"""
Compute per-filebase switchability fractions from the output of
batch_switchability.py, with optional exclusion of rows with anomalously
inflated yields.

A CRN is switchable when its dominant_species field contains more than
one comma-separated species name.  For each unique filebase (fixed network
topology and stoichiometry) this script counts total CRNs, switchable CRNs,
and their ratio.

Usage
-----
    python frac_switchable.py <input_csv> <output_csv>
                              [--bad_rows bad.csv]

Arguments
---------
    input_csv       : CSV produced by batch_switchability.py, with fields:
                      filebase, crn_index, reactants, dominant_species,
                      max_yields, dominant_counts, best_max_yield,
                      n_valid_points, n_grid_points, switch_degree,
                      switch_matrix
    output_csv      : output CSV with fields:
                      filebase, total_crn, num_sw, frac_sw

Note
----
    A CRN is counted as switchable only when it has more than one dominant
    species AND every dominant species achieves max_yield >= 0.5.  Edit
    yield_threshold in the script to change this cutoff.
    --bad_rows      : optional CSV with the same structure as input_csv
                      containing rows with anomalously inflated yields.
                      Rows matching on (filebase, crn_index) are excluded
                      from the analysis before aggregation.
"""

import sys
import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description='Per-filebase switchability fractions from '
                    'batch_switchability output.'
    )
    parser.add_argument('input_csv',  type=str,
                        help='Input CSV from batch_switchability.py.')
    parser.add_argument('output_csv', type=str,
                        help='Output CSV with per-filebase fractions.')
    parser.add_argument('--bad_rows', type=str, default=None,
                        help='Optional CSV with the same structure as '
                             'input_csv containing rows to exclude. '
                             'Rows are matched on (filebase, crn_index).')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load input
    # -------------------------------------------------------------------------
    df = pd.read_csv(args.input_csv, dtype={'dominant_species': str})
    print(f"Loaded {len(df)} rows from {args.input_csv}", flush=True)

    # -------------------------------------------------------------------------
    # Exclude bad rows if provided
    # -------------------------------------------------------------------------
    if args.bad_rows is not None:
        bad = pd.read_csv(args.bad_rows, usecols=['filebase', 'crn_index'])
        n_before = len(df)

        # Anti-join: keep rows in df whose (filebase, crn_index) does NOT
        # appear in bad.  We do this with a left merge + indicator, then
        # keep only the rows that were in the left table only.
        merged = df.merge(
            bad[['filebase', 'crn_index']].drop_duplicates(),
            on=['filebase', 'crn_index'],
            how='left',
            indicator=True,
        )
        df = df[merged['_merge'] == 'left_only'].copy()

        n_removed = n_before - len(df)
        print(f"Bad rows file       : {args.bad_rows}", flush=True)
        print(f"Rows in bad file    : {len(bad)}", flush=True)
        print(f"Rows removed        : {n_removed}", flush=True)
        print(f"Rows remaining      : {len(df)}", flush=True)
    else:
        print("No bad_rows file supplied — using all rows.", flush=True)

    if len(df) == 0:
        print("No rows remaining after exclusion — nothing to aggregate.",
              flush=True)
        pd.DataFrame(columns=['filebase', 'total_crn', 'num_sw', 'frac_sw']
                     ).to_csv(args.output_csv, index=False)
        return

    # -------------------------------------------------------------------------
    # Determine switchability per row.
    #
    # A CRN is switchable when ALL of the following hold:
    #   1. dominant_species contains more than one comma-separated name
    #      (i.e. more than one species was ever dominant across grid points)
    #   2. Every dominant species has a high max_yield >= yield_threshold
    #      (i.e. each dominant species genuinely dominates somewhere with
    #      high yield, not just marginally).
    #
    # Condition 2 is checked by parsing the max_yields field, which is a
    # comma-separated string of floats in the same order as dominant_species.
    # ALL entries must be >= yield_threshold (not just any one of them).
    #
    # Edge cases:
    #   - NaN / empty dominant_species -> not switchable
    #   - Single species -> not switchable (condition 1 fails)
    #   - max_yields NaN or unparseable -> not switchable (safe default)
    # -------------------------------------------------------------------------
    yield_threshold = 0.5   # each dominant species must achieve this yield

    def is_switchable(row):
        ds = row['dominant_species']
        my = row['max_yields']

        # Condition 1: more than one dominant species
        if pd.isna(ds) or str(ds).strip() == '':
            return False
        if str(ds).count(',') < 1:
            return False

        # Condition 2: every max_yield >= threshold
        if pd.isna(my) or str(my).strip() == '':
            return False
        try:
            yields = [float(v) for v in str(my).split(',')]
        except ValueError:
            return False   # unparseable — treat as not switchable

        # ALL yields must meet the threshold (not just any one)
        return all(y >= yield_threshold for y in yields)

    df['switchable'] = df.apply(is_switchable, axis=1)

    # -------------------------------------------------------------------------
    # Aggregate per filebase
    # -------------------------------------------------------------------------
    agg = df.groupby('filebase').agg(
        total_crn=('switchable', 'count'),
        num_sw=('switchable', 'sum'),
    ).reset_index()

    agg['frac_sw'] = agg['num_sw'] / agg['total_crn']

    # -------------------------------------------------------------------------
    # Write output
    # -------------------------------------------------------------------------
    agg = agg[['filebase', 'total_crn', 'num_sw', 'frac_sw']]
    agg.to_csv(args.output_csv, index=False, float_format='%.6f')

    print(f"Filebases processed : {len(agg)}", flush=True)
    print(f"Total CRNs          : {agg['total_crn'].sum()}", flush=True)
    print(f"Total switchable    : {agg['num_sw'].sum()}", flush=True)
    overall_frac = agg['num_sw'].sum() / agg['total_crn'].sum()
    print(f"Overall frac_sw     : {overall_frac:.4f}", flush=True)
    print(f"Output written to   : {args.output_csv}", flush=True)


if __name__ == '__main__':
    main()
