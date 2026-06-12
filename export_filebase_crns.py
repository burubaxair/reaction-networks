"""
Export all CRNs for a specified filebase whose switchability_degree falls
within [--min_degree, --max_degree].

Reads batch_switchability3.py output, filters to the requested filebase
and degree range (only rows with a finite switchability_degree are considered),
then extracts reactants and kinetic rate constants from the corresponding
_crns.parquet file.

Output CSV columns
------------------
    filebase, crn_index,
    gml_file, meta_file, crns_file,
    reactants, kf, kb,
    switchability_degree

All multi-value fields use '|' as internal separator.

Usage
-----
    python export_filebase_crns.py <switch_csv> <parquet_dir> <gml_dir>
                                   <filebase> <output_csv>
                                   [--min_degree 0.0]
                                   [--max_degree inf]
"""

import io
import os
import sys
import argparse

import numpy as np
import pandas as pd


def bytes_to_array(b):
    return np.load(io.BytesIO(b))['arr']


def main():
    parser = argparse.ArgumentParser(
        description='Export all CRNs for a specified filebase within a '
                    'switchability_degree range.'
    )
    parser.add_argument('switch_csv',  type=str,
                        help='CSV from batch_switchability3.py.')
    parser.add_argument('parquet_dir', type=str,
                        help='Directory with *_meta.parquet and '
                             '*_crns.parquet files.')
    parser.add_argument('gml_dir',    type=str,
                        help='Directory with *.gml files.')
    parser.add_argument('filebase',   type=str,
                        help='The specific filebase to export.')
    parser.add_argument('output_csv', type=str,
                        help='Output CSV path.')
    parser.add_argument('--min_degree', type=float, default=0.0,
                        help='Minimum switchability_degree (default 0.0).')
    parser.add_argument('--max_degree', type=float, default=np.inf,
                        help='Maximum switchability_degree (default inf).')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load switch CSV, filter to the requested filebase and degree range.
    # Only rows with a finite switchability_degree are eligible.
    # -------------------------------------------------------------------------
    sw = pd.read_csv(args.switch_csv)
    print(f"Total rows in switch CSV : {len(sw)}", flush=True)

    # Filter to requested filebase
    sw = sw[sw['filebase'] == args.filebase]
    print(f"Rows for filebase '{args.filebase}': {len(sw)}", flush=True)

    if len(sw) == 0:
        print(f"Filebase '{args.filebase}' not found in switch CSV.",
              flush=True)
        sys.exit(1)

    # Keep only rows with a finite switchability_degree
    sw = sw[sw['switchability_degree'].notna()].copy()
    print(f"Rows with finite switchability_degree: {len(sw)}", flush=True)

    # Apply degree range
    sw = sw[
        (sw['switchability_degree'] >= args.min_degree) &
        (sw['switchability_degree'] <= args.max_degree)
    ].reset_index(drop=True)
    print(f"Rows in degree range "
          f"[{args.min_degree}, {args.max_degree}]: {len(sw)}", flush=True)

    if len(sw) == 0:
        print("No CRNs match the criteria — nothing to export.", flush=True)
        sys.exit(0)

    # -------------------------------------------------------------------------
    # Build file paths
    # -------------------------------------------------------------------------
    meta_path = os.path.join(args.parquet_dir,
                             f"{args.filebase}_meta.parquet")
    crns_path = os.path.join(args.parquet_dir,
                             f"{args.filebase}_crns.parquet")
    gml_path  = os.path.join(args.gml_dir, f"{args.filebase}.gml")

    for p in [meta_path, crns_path]:
        if not os.path.exists(p):
            print(f"ERROR: file not found: {p}", file=sys.stderr)
            sys.exit(1)

    gml_path_out = gml_path if os.path.exists(gml_path) else ''
    if not gml_path_out:
        print(f"WARNING: GML not found at {gml_path}", file=sys.stderr)

    # -------------------------------------------------------------------------
    # Load meta (for reactions list) and crns parquet
    # -------------------------------------------------------------------------
    try:
        meta      = pd.read_parquet(meta_path).iloc[0]
        reactions = list(meta['reactions'])
    except Exception as e:
        print(f"ERROR reading meta {meta_path}: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        crns_df = pd.read_parquet(crns_path)
    except Exception as e:
        print(f"ERROR reading crns {crns_path}: {e}", file=sys.stderr)
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Extract kinetic parameters for each matching CRN
    # -------------------------------------------------------------------------
    output_rows = []

    for _, sw_row in sw.iterrows():
        crn_index = int(sw_row['crn_index'])

        if crn_index >= len(crns_df):
            print(f"  SKIP crn_index={crn_index}: out of range "
                  f"(file has {len(crns_df)} rows).", file=sys.stderr)
            continue

        crn_row   = crns_df.iloc[crn_index]
        reactants = list(crn_row['reactants'])

        try:
            kf = bytes_to_array(crn_row['kf'])
            kb = bytes_to_array(crn_row['kb'])
        except Exception as e:
            print(f"  ERROR extracting kf/kb for crn_index={crn_index}: "
                  f"{e}", file=sys.stderr)
            continue

        output_rows.append({
            'filebase'            : args.filebase,
            'crn_index'           : crn_index,
            'gml_file'            : gml_path_out,
            'meta_file'           : meta_path,
            'crns_file'           : crns_path,
            'reactants'           : '|'.join(reactants),
            'kf'                  : '|'.join(f"{v:.10g}" for v in kf),
            'kb'                  : '|'.join(f"{v:.10g}" for v in kb),
            'switchability_degree': sw_row['switchability_degree'],
        })

    if not output_rows:
        print("No rows extracted — output file not written.", flush=True)
        sys.exit(1)

    col_order = [
        'filebase', 'crn_index',
        'gml_file', 'meta_file', 'crns_file',
        'reactants', 'kf', 'kb',
        'switchability_degree',
    ]
    out_df = pd.DataFrame(output_rows)[col_order]
    out_df.to_csv(args.output_csv, index=False)

    print(f"\nExported {len(out_df)} CRNs.", flush=True)
    print(f"switchability_degree range in output: "
          f"{out_df['switchability_degree'].min():.4f} – "
          f"{out_df['switchability_degree'].max():.4f}", flush=True)
    print(f"Output written to {args.output_csv}", flush=True)


if __name__ == '__main__':
    main()
