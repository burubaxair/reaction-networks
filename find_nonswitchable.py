"""
Find filebases where no CRN is switchable.

A filebase is non-switchable if every CRN in it has exactly one dominant
species (dominant_species field contains no comma).

Rows present in bad_switch.csv (matched on filebase + crn_index) are
excluded before the analysis.

Usage
-----
    python find_nonswitchable.py <switch_csv> <output_txt>
                                 [--bad_rows bad_switch.csv]

Arguments
---------
    switch_csv  : CSV produced by batch_switchability.py
    output_txt  : output text file, one filebase per line
    --bad_rows  : optional CSV with the same structure as switch_csv;
                  rows matching on (filebase, crn_index) are excluded
"""

import sys
import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description='Find filebases with no switchable CRNs.'
    )
    parser.add_argument('switch_csv',  type=str,
                        help='CSV from batch_switchability.py.')
    parser.add_argument('output_txt',  type=str,
                        help='Output text file: one non-switchable '
                             'filebase per line.')
    parser.add_argument('--bad_rows',  type=str, default=None,
                        help='Optional CSV with rows to exclude, matched '
                             'on (filebase, crn_index).')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load main CSV
    # -------------------------------------------------------------------------
    df = pd.read_csv(args.switch_csv, dtype={'dominant_species': str})
    print(f"Loaded {len(df)} rows from {args.switch_csv}", flush=True)

    # -------------------------------------------------------------------------
    # Exclude bad rows
    # -------------------------------------------------------------------------
    if args.bad_rows is not None:
        bad = pd.read_csv(args.bad_rows,
                          usecols=['filebase', 'crn_index'])
        n_before = len(df)
        merged = df.merge(
            bad[['filebase', 'crn_index']].drop_duplicates(),
            on=['filebase', 'crn_index'],
            how='left',
            indicator=True,
        )
        df = df[merged['_merge'] == 'left_only'].copy()
        print(f"Excluded {n_before - len(df)} bad rows "
              f"({len(bad)} rows in bad file).", flush=True)

    if len(df) == 0:
        print("No rows remaining after exclusion.", flush=True)
        open(args.output_txt, 'w').close()
        return

    # -------------------------------------------------------------------------
    # Mark each row as switchable or not.
    # A row is switchable when dominant_species contains at least one comma
    # (i.e. more than one dominant species).
    # -------------------------------------------------------------------------
    def is_switchable(val):
        if pd.isna(val) or str(val).strip() == '':
            return False
        return str(val).count(',') >= 1

    df['switchable'] = df['dominant_species'].apply(is_switchable)

    # -------------------------------------------------------------------------
    # Find filebases where NO row is switchable.
    # Group by filebase and check if the maximum of 'switchable' is False
    # (i.e. not a single switchable CRN exists for that filebase).
    # -------------------------------------------------------------------------
    grouped = df.groupby('filebase')['switchable'].any()
    # grouped is a boolean Series: True if at least one switchable CRN exists
    nonswitchable_filebases = sorted(grouped[~grouped].index.tolist())

    total_filebases = grouped.shape[0]
    print(f"Total filebases     : {total_filebases}", flush=True)
    print(f"Non-switchable      : {len(nonswitchable_filebases)}", flush=True)
    print(f"Switchable          : "
          f"{total_filebases - len(nonswitchable_filebases)}", flush=True)

    # -------------------------------------------------------------------------
    # Write output
    # -------------------------------------------------------------------------
    with open(args.output_txt, 'w') as f:
        for fb in nonswitchable_filebases:
            f.write(fb + '\n')

    print(f"Written to {args.output_txt}", flush=True)


if __name__ == '__main__':
    main()
