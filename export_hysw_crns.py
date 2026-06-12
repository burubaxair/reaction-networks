"""
Export all high_yield_switchable CRNs with their kinetic parameters and
file paths, for downstream analysis or refined-grid re-integration.

Reads batch_switchability3.py output, filters to high_yield_switchable=True
rows, then for each CRN opens the corresponding _meta.parquet and
_crns.parquet files to extract reactants, kf, kb.

Network size (n_species, n_reactions) is read from the meta parquet file.

Output CSV columns
------------------
    filebase            network identifier
    crn_index           0-based row index within the crns parquet file
    n_species           number of species in the network
    n_reactions         number of reactions in the network
    gml_file            full path to the .gml file
    meta_file           full path to the _meta.parquet file
    crns_file           full path to the _crns.parquet file
    reactants           pipe-separated reactant species names
    kf                  pipe-separated forward rate constants
                        (same order as reactions in the meta file)
    kb                  pipe-separated reverse rate constants
    conc1               pipe-separated concentrations where switch_ratio1
                        is maximised (from batch_switchability3.py)
    conc2               pipe-separated concentrations where switch_ratio2
                        is maximised (from batch_switchability3.py)
    switchability_degree  degree value from batch_switchability3.py

Usage
-----
    python export_hysw_crns.py <switch_csv> <parquet_dir> <gml_dir> <output_csv>

Arguments
---------
    switch_csv   : CSV from batch_switchability3.py
    parquet_dir  : directory containing *_meta.parquet and *_crns.parquet
    gml_dir      : directory containing *.gml files
    output_csv   : output CSV path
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
        description='Export high_yield_switchable CRNs with kinetic '
                    'parameters for downstream analysis.'
    )
    parser.add_argument('switch_csv',  type=str,
                        help='CSV from batch_switchability3.py.')
    parser.add_argument('parquet_dir', type=str,
                        help='Directory with *_meta.parquet and '
                             '*_crns.parquet files.')
    parser.add_argument('gml_dir',    type=str,
                        help='Directory with *.gml files.')
    parser.add_argument('output_csv', type=str,
                        help='Output CSV path.')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load switchability CSV and filter to high_yield_switchable rows
    # -------------------------------------------------------------------------
    sw = pd.read_csv(args.switch_csv)
    print(f"Total rows in switch CSV : {len(sw)}", flush=True)

    # Coerce boolean column — pd.read_csv may read it as string
    col = 'high_yield_switchable'
    if sw[col].dtype == object:
        sw[col] = sw[col].map({'True': True, 'False': False,
                                True: True, False: False})

    sw = sw[sw[col] == True].reset_index(drop=True)
    print(f"high_yield_switchable rows: {len(sw)}", flush=True)

    if len(sw) == 0:
        print("No high_yield_switchable CRNs found — nothing to export.",
              flush=True)
        pd.DataFrame(columns=[
            'filebase', 'crn_index', 'n_species', 'n_reactions',
            'gml_file', 'meta_file', 'crns_file',
            'reactants', 'kf', 'kb', 'conc1', 'conc2',
            'switchability_degree',
        ]).to_csv(args.output_csv, index=False)
        return

    # -------------------------------------------------------------------------
    # Group by filebase so each parquet file is opened once
    # -------------------------------------------------------------------------
    output_rows = []

    for filebase, group in sw.groupby('filebase'):

        meta_path = os.path.join(args.parquet_dir,
                                 f"{filebase}_meta.parquet")
        crns_path = os.path.join(args.parquet_dir,
                                 f"{filebase}_crns.parquet")
        gml_path  = os.path.join(args.gml_dir, f"{filebase}.gml")

        # Validate parquet paths
        missing = [p for p in [meta_path, crns_path]
                   if not os.path.exists(p)]
        if missing:
            print(f"  SKIP {filebase}: missing {missing}", file=sys.stderr)
            continue

        gml_path_out = gml_path if os.path.exists(gml_path) else ''
        if not gml_path_out:
            print(f"  WARNING {filebase}: GML not found at {gml_path}",
                  file=sys.stderr)

        # Load meta: species, reactions lists
        try:
            meta      = pd.read_parquet(meta_path).iloc[0]
            species   = list(meta['species'])
            reactions = list(meta['reactions'])
        except Exception as e:
            print(f"  ERROR reading meta {meta_path}: {e}", file=sys.stderr)
            continue

        n_species   = len(species)
        n_reactions = len(reactions)

        # Load crns parquet once for this filebase
        try:
            crns_df = pd.read_parquet(crns_path)
        except Exception as e:
            print(f"  ERROR reading crns {crns_path}: {e}", file=sys.stderr)
            continue

        # Extract each sampled CRN from this filebase
        for _, sw_row in group.iterrows():
            crn_index = int(sw_row['crn_index'])

            if crn_index >= len(crns_df):
                print(f"  SKIP {filebase} crn_index={crn_index}: "
                      f"out of range (file has {len(crns_df)} rows).",
                      file=sys.stderr)
                continue

            crn_row   = crns_df.iloc[crn_index]
            reactants = list(crn_row['reactants'])

            try:
                kf = bytes_to_array(crn_row['kf'])
                kb = bytes_to_array(crn_row['kb'])
            except Exception as e:
                print(f"  ERROR extracting kf/kb for {filebase} "
                      f"crn_index={crn_index}: {e}", file=sys.stderr)
                continue

            # Pipe-separated so no CSV field contains a comma
            output_rows.append({
                'filebase'            : filebase,
                'crn_index'           : crn_index,
                'n_species'           : n_species,
                'n_reactions'         : n_reactions,
                'gml_file'            : gml_path_out,
                'meta_file'           : meta_path,
                'crns_file'           : crns_path,
                'reactants'           : '|'.join(reactants),
                'kf'                  : '|'.join(f"{v:.10g}" for v in kf),
                'kb'                  : '|'.join(f"{v:.10g}" for v in kb),
                'conc1'               : sw_row.get('conc1', ''),
                'conc2'               : sw_row.get('conc2', ''),
                'switchability_degree': sw_row['switchability_degree'],
            })

    if not output_rows:
        print("No rows extracted — output file not written.", flush=True)
        sys.exit(1)

    col_order = [
        'filebase', 'crn_index', 'n_species', 'n_reactions',
        'gml_file', 'meta_file', 'crns_file',
        'reactants', 'kf', 'kb', 'conc1', 'conc2',
        'switchability_degree',
    ]
    out_df = pd.DataFrame(output_rows)[col_order]
    out_df.to_csv(args.output_csv, index=False)

    print(f"\nExported {len(out_df)} high_yield_switchable CRNs.",
          flush=True)
    print(f"switchability_degree range: "
          f"{out_df['switchability_degree'].min():.4f} – "
          f"{out_df['switchability_degree'].max():.4f}", flush=True)
    print(f"Output written to {args.output_csv}", flush=True)


if __name__ == '__main__':
    main()
