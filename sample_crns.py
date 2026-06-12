"""
Randomly sample CRNs from batch_switchability3.py output and extract
all information needed to re-run the kinetic equations on a refined grid.

For each sampled CRN the script reads the corresponding _crns.parquet file,
extracts the reactants and kinetic rate constants (kf, kb), and writes them
to an output CSV together with the filebase, crn_index, switchability_degree,
and the path to the GML file needed to reconstruct the stoichiometric matrix.

Output CSV columns
------------------
    filebase            : network identifier
    crn_index           : row index within the yields file
    gml_file            : full path to the .gml file (constructed from
                          gml_dir / filebase.gml)
    meta_file           : full path to the _meta.parquet file
    crns_file           : full path to the _crns.parquet file
    reactants           : pipe-separated reactant species names
    kf                  : pipe-separated forward rate constants (same order
                          as reactions in the meta file)
    kb                  : pipe-separated reverse rate constants
    switchability_degree: the degree value from the input CSV

Usage
-----
    python sample_crns.py <switch_csv> <parquet_dir> <gml_dir> <output_csv>
                          [--n_samples 1000]
                          [--min_degree 0.0]
                          [--max_degree inf]
                          [--seed 42]

Arguments
---------
    switch_csv   : CSV produced by batch_switchability3.py
    parquet_dir  : directory containing *_meta.parquet and *_crns.parquet
    gml_dir      : directory containing *.gml files
    output_csv   : output CSV with sampled CRN details
    --n_samples  : number of CRNs to sample (default 1000)
    --min_degree : minimum switchability_degree to include (default 0.0)
    --max_degree : maximum switchability_degree to include (default inf)
    --seed       : random seed for reproducibility (default 42)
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
        description='Sample CRNs from switchability CSV and extract '
                    'kinetic parameters for refined-grid re-integration.'
    )
    parser.add_argument('switch_csv',  type=str,
                        help='CSV from batch_switchability3.py.')
    parser.add_argument('parquet_dir', type=str,
                        help='Directory containing *_meta.parquet and '
                             '*_crns.parquet files.')
    parser.add_argument('gml_dir',    type=str,
                        help='Directory containing *.gml files.')
    parser.add_argument('output_csv', type=str,
                        help='Output CSV with sampled CRN parameters.')
    parser.add_argument('--n_samples', type=int, default=1000,
                        help='Number of CRNs to sample (default 1000).')
    parser.add_argument('--min_degree', type=float, default=0.0,
                        help='Minimum switchability_degree (default 0.0).')
    parser.add_argument('--max_degree', type=float, default=np.inf,
                        help='Maximum switchability_degree (default inf).')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default 42).')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load the switchability CSV and filter to rows with a finite
    # switchability_degree within the requested range.
    #
    # We require switchability_degree to be finite (not NaN) — this is the
    # primary filter that selects CRNs for which the degree was actually
    # computed.  Then we apply the min/max bounds.
    # -------------------------------------------------------------------------
    print(f"Loading {args.switch_csv} ...", flush=True)
    sw_df = pd.read_csv(args.switch_csv)
    print(f"Total rows in switch CSV: {len(sw_df)}", flush=True)

    # Keep only rows with a finite switchability_degree
    sw_df = sw_df[sw_df['switchability_degree'].notna()].copy()
    print(f"Rows with finite switchability_degree: {len(sw_df)}", flush=True)

    # Apply degree range filter
    sw_df = sw_df[
        (sw_df['switchability_degree'] >= args.min_degree) &
        (sw_df['switchability_degree'] <= args.max_degree)
    ].copy()
    print(f"Rows within degree range "
          f"[{args.min_degree}, {args.max_degree}]: {len(sw_df)}", flush=True)

    if len(sw_df) == 0:
        print("No CRNs match the criteria — nothing to sample.", flush=True)
        sys.exit(0)

    # -------------------------------------------------------------------------
    # Sample up to n_samples rows.  If fewer rows are available than requested,
    # use all of them and print a warning.
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(args.seed)

    n_available = len(sw_df)
    if n_available <= args.n_samples:
        print(f"Warning: only {n_available} CRNs available "
              f"(requested {args.n_samples}) — using all.", flush=True)
        sampled = sw_df.reset_index(drop=True)
    else:
        chosen_indices = rng.choice(n_available, size=args.n_samples,
                                    replace=False)
        sampled = sw_df.iloc[chosen_indices].reset_index(drop=True)

    print(f"Sampled {len(sampled)} CRNs.", flush=True)

    # -------------------------------------------------------------------------
    # For each sampled CRN, open the corresponding _crns.parquet file and
    # extract reactants, kf, kb from the specific row identified by crn_index.
    #
    # We group by filebase to avoid re-opening the same parquet file multiple
    # times — a filebase can appear more than once when multiple CRNs from
    # the same network were sampled.
    # -------------------------------------------------------------------------
    output_rows = []

    # Group sampled CRNs by filebase so we open each parquet file once
    for filebase, group in sampled.groupby('filebase'):

        meta_path = os.path.join(args.parquet_dir,
                                 f"{filebase}_meta.parquet")
        crns_path = os.path.join(args.parquet_dir,
                                 f"{filebase}_crns.parquet")
        gml_path  = os.path.join(args.gml_dir, f"{filebase}.gml")

        # Validate paths before loading
        missing = [p for p in [meta_path, crns_path] if not os.path.exists(p)]
        if missing:
            print(f"  SKIP {filebase}: missing files {missing}",
                  file=sys.stderr)
            continue

        if not os.path.exists(gml_path):
            print(f"  WARNING {filebase}: GML not found at {gml_path} "
                  f"— gml_file column will be empty.", file=sys.stderr)
            gml_path_out = ''
        else:
            gml_path_out = gml_path

        # Load metadata to get the ordered reactions list.
        # kf and kb arrays are indexed by reaction order from the meta file.
        try:
            meta      = pd.read_parquet(meta_path).iloc[0]
            reactions = list(meta['reactions'])
        except Exception as e:
            print(f"  ERROR reading meta {meta_path}: {e}", file=sys.stderr)
            continue

        # Load crns parquet once per filebase
        try:
            crns_df = pd.read_parquet(crns_path)
        except Exception as e:
            print(f"  ERROR reading crns {crns_path}: {e}", file=sys.stderr)
            continue

        # Extract data for each sampled CRN from this filebase
        for _, sw_row in group.iterrows():
            crn_index = int(sw_row['crn_index'])

            if crn_index >= len(crns_df):
                print(f"  SKIP {filebase} crn_index={crn_index}: "
                      f"index out of range (file has {len(crns_df)} rows).",
                      file=sys.stderr)
                continue

            crn_row   = crns_df.iloc[crn_index]
            reactants = list(crn_row['reactants'])

            # kf and kb are stored as compressed numpy arrays.
            # They are 1-D float64 arrays ordered by the `reactions` list
            # from the meta file.
            try:
                kf = bytes_to_array(crn_row['kf'])
                kb = bytes_to_array(crn_row['kb'])
            except Exception as e:
                print(f"  ERROR extracting kf/kb for {filebase} "
                      f"crn_index={crn_index}: {e}", file=sys.stderr)
                continue

            # Serialise as pipe-separated strings so they can be stored in
            # a single CSV field without ambiguity.
            # Format matches the reaction order in meta['reactions'].
            reactants_str = '|'.join(reactants)
            kf_str        = '|'.join(f"{v:.10g}" for v in kf)
            kb_str        = '|'.join(f"{v:.10g}" for v in kb)

            output_rows.append({
                'filebase'            : filebase,
                'crn_index'           : crn_index,
                'gml_file'            : gml_path_out,
                'meta_file'           : meta_path,
                'crns_file'           : crns_path,
                'reactants'           : reactants_str,
                'kf'                  : kf_str,
                'kb'                  : kb_str,
                'switchability_degree': sw_row['switchability_degree'],
            })

    if not output_rows:
        print("No rows extracted — output file not written.", flush=True)
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Write output CSV.
    # All multi-value fields (reactants, kf, kb) use '|' as internal
    # separator so no field contains a comma — no quoting needed.
    # -------------------------------------------------------------------------
    col_order = [
        'filebase', 'crn_index',
        'gml_file', 'meta_file', 'crns_file',
        'reactants', 'kf', 'kb',
        'switchability_degree',
    ]
    out_df = pd.DataFrame(output_rows)[col_order]
    out_df.to_csv(args.output_csv, index=False)

    print(f"\nExtracted {len(out_df)} CRN records.", flush=True)
    print(f"switchability_degree range in sample: "
          f"{out_df['switchability_degree'].min():.4f} – "
          f"{out_df['switchability_degree'].max():.4f}", flush=True)
    print(f"Output written to {args.output_csv}", flush=True)


if __name__ == '__main__':
    main()
