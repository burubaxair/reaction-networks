"""
Print yield array sliced to selected species for one CRN.

Usage
-----
    python show_yields_selected.py [-h] [--crn_index N]
                                   meta_file ylds_file species [species ...]

Example
-------
    python show_yields_selected.py net_meta.parquet net_yields.parquet
                                   s4 s5 s11
    python show_yields_selected.py net_meta.parquet net_yields.parquet
                                   s4 s5 s11 --crn_index 7
"""

import io
import argparse
import numpy as np
import pandas as pd


def bytes_to_array(b):
    return np.load(io.BytesIO(b))['arr']


def main():
    parser = argparse.ArgumentParser(
        description='Show yields for selected species in one CRN.'
    )
    parser.add_argument('meta_file',  type=str,
                        help='Path to the *_meta.parquet file.')
    parser.add_argument('ylds_file',  type=str,
                        help='Path to the yields .parquet file.')
    parser.add_argument('species',    type=str, nargs='+',
                        help='One or more species names to display, '
                             'e.g.  s4 s5 s11')
    parser.add_argument('--crn_index', type=int, default=0,
                        help='0-based CRN index to inspect (default: 0).')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load metadata
    # -------------------------------------------------------------------------
    meta         = pd.read_parquet(args.meta_file).iloc[0]
    all_species  = list(meta['species'])
    conc_grid    = bytes_to_array(meta['conc_grid'])

    # Validate requested species and get their indices in the species list
    selected = []
    for sp in args.species:
        if sp not in all_species:
            print(f"WARNING: '{sp}' not found in species list {all_species} "
                  f"— skipped.")
        else:
            selected.append(sp)

    if not selected:
        print(f"ERROR: none of the requested species {args.species} exist.")
        return

    s_indices = [all_species.index(sp) for sp in selected]

    # -------------------------------------------------------------------------
    # Load yields for the requested CRN
    # -------------------------------------------------------------------------
    ylds_df   = pd.read_parquet(args.ylds_file)
    n_crns    = len(ylds_df)

    crn_index = args.crn_index
    if crn_index >= n_crns:
        print(f"crn_index {crn_index} out of range (0..{n_crns-1}), using 0.")
        crn_index = 0

    row       = ylds_df.iloc[crn_index]
    reactants = list(row['reactants'])
    yields    = bytes_to_array(row['yields'])
    # shape: (num_c,)*n_reactants + (n_all_species,)

    # Slice the last (species) axis to keep only the selected species
    # np.take along the last axis preserves all grid axes unchanged
    yields_selected = np.take(yields, s_indices, axis=-1)
    # shape: (num_c,)*n_reactants + (len(selected),)

    # -------------------------------------------------------------------------
    # Print
    # -------------------------------------------------------------------------
    print(f"All species ({len(all_species)}): {all_species}")
    print(f"Selected species ({len(selected)}): {selected}")
    print(f"Conc grid ({len(conc_grid)} points): {conc_grid}")
    print(f"CRN {crn_index} — reactants: {reactants}")
    print(f"Yield array shape (selected): {yields_selected.shape}")
    print(f"  axes: {reactants} + {selected}")
    print()
    print(yields_selected)


if __name__ == '__main__':
    main()
