"""
Print species list and yield array for one CRN from a yields parquet file.

Usage
-----
    python show_yields.py [-h] [--crn_index N] meta_file ylds_file
"""

import io
import argparse
import numpy as np
import pandas as pd


def bytes_to_array(b):
    return np.load(io.BytesIO(b))['arr']


def main():
    parser = argparse.ArgumentParser(
        description='Show species list and yield array for one CRN.'
    )
    parser.add_argument('meta_file',  type=str,
                        help='Path to the *_meta.parquet file.')
    parser.add_argument('ylds_file',  type=str,
                        help='Path to the yields .parquet file.')
    parser.add_argument('--crn_index', type=int, default=0,
                        help='0-based CRN index to inspect (default: 0).')
    args = parser.parse_args()

    meta      = pd.read_parquet(args.meta_file).iloc[0]
    species   = list(meta['species'])
    conc_grid = bytes_to_array(meta['conc_grid'])

    ylds_df   = pd.read_parquet(args.ylds_file)
    n_crns    = len(ylds_df)

    crn_index = args.crn_index
    if crn_index >= n_crns:
        print(f"crn_index {crn_index} out of range (0..{n_crns-1}), using 0.")
        crn_index = 0

    row       = ylds_df.iloc[crn_index]
    reactants = list(row['reactants'])
    yields    = bytes_to_array(row['yields'])

    print(f"Species ({len(species)}): {species}")
    print(f"Conc grid ({len(conc_grid)} points): {conc_grid}")
    print(f"CRN {crn_index} — reactants: {reactants}")
    print(f"Yield array shape: {yields.shape}")
    print()
    print(yields)


if __name__ == '__main__':
    main()
