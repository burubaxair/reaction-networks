"""
Analysis script for the Parquet files produced by nets_final_cons_df.py.

Usage
-----
    python analyze_crns.py <meta_file> <crns_file> [--crn_index N]

Arguments
---------
    meta_file  : path to the *_meta.parquet file
    crns_file  : path to the *_crns.parquet file
    --crn_index: index (0-based row number) of the CRN to inspect in detail
                 (default: 0)
"""

import io
import sys
import argparse
import numpy as np
import pandas as pd


# =============================================================================
# Array deserialisation helper (mirrors array_to_bytes in nets_final_cons.py)
# =============================================================================

def bytes_to_array(b):
    """
    Deserialise a numpy array that was stored as compressed bytes by
    np.savez_compressed(buf, arr=array).
    The key 'arr' is the fixed name used during serialisation.
    """
    return np.load(io.BytesIO(b))['arr']


# =============================================================================
# Main analysis function
# =============================================================================

def analyze(meta_file, crns_file, crn_index=0):

    # -------------------------------------------------------------------------
    # 1. Load files
    # -------------------------------------------------------------------------

    # The metadata file has exactly one row per GML file.
    # Columns: species (list), reactions (list), conc_grid (bytes -> 1-D array)
    meta_df = pd.read_parquet(meta_file)
    if len(meta_df) != 1:
        raise ValueError(
            f"Expected exactly 1 row in meta file, found {len(meta_df)}"
        )
    meta = meta_df.iloc[0]

    # Ordered list of all species in the network
    species = list(meta['species'])

    # Ordered list of all reactions in the network
    reactions = list(meta['reactions'])

    # 1-D numpy array of concentration grid values, e.g. [0.1, 0.3, 0.5, 0.7, 0.9]
    conc_grid = bytes_to_array(meta['conc_grid'])

    print("=" * 60)
    print("METADATA")
    print("=" * 60)
    print(f"Species    ({len(species)}): {species}")
    print(f"Reactions  ({len(reactions)}): {reactions}")
    print(f"Conc grid  ({len(conc_grid)} points): {conc_grid}")

    # -------------------------------------------------------------------------
    # 2. Load CRN records
    # -------------------------------------------------------------------------

    # Each row is one CRN.
    # Columns:
    #   reactants  : list[str]  ordered reactant species names
    #   kf         : bytes      -> 1-D float64 array, length = n_reactions
    #   kb         : bytes      -> 1-D float64 array, length = n_reactions
    #   final_conc : bytes      -> N-D float64 array,
    #                             shape = (num_c,)*n_reactants + (n_species,)
    crns_df = pd.read_parquet(crns_file)

    print("Columns:", list(crns_df.columns))
    print("Shape:", crns_df.shape)
    print(crns_df.iloc[0])

    n_crns = len(crns_df)

    print()
    print("=" * 60)
    print("CRN FILE OVERVIEW")
    print("=" * 60)
    print(f"Total CRN records : {n_crns}")

    if n_crns == 0:
        print("No CRN records to analyse.")
        return

    # -------------------------------------------------------------------------
    # 3. Count CRNs where final_conc is not entirely NaN
    #
    # A CRN record has final_conc = NaN at every grid point either because:
    #   - all integrations failed, or
    #   - all grid points had zero flux
    # We consider a CRN "valid" if at least one grid point succeeded (non-NaN).
    # -------------------------------------------------------------------------

    def count_non_nan(row):
        """
        Return the number of non-NaN entries in the final_conc array of a row.
        Each "entry" is one (grid_point, species) pair.
        """
        arr = bytes_to_array(row['final_conc'])
        return int(np.sum(~np.isnan(arr)))

    # Apply to every row — this deserialises every final_conc array once.
    # For large files this can take a moment; it is unavoidable if we want
    # per-row statistics.
    crns_df['n_non_nan'] = crns_df.apply(count_non_nan, axis=1)

    # A CRN is "valid" if it has at least one non-NaN concentration value
    n_valid = int((crns_df['n_non_nan'] > 0).sum())

    # Total number of values in one final_conc array:
    # (num_c ^ n_reactants) * n_species
    # We compute it from the first row so we don't hard-code num_c or n_species.
    first_arr   = bytes_to_array(crns_df.iloc[0]['final_conc'])
    total_per_crn = first_arr.size   # num_c^n_reactants * n_species

    print(f"CRNs with at least one non-NaN value : {n_valid} / {n_crns}")
    print(f"CRNs that are entirely NaN           : {n_crns - n_valid} / {n_crns}")
    print()
    print(f"Shape of final_conc array (first CRN): {first_arr.shape}")
    print(f"  -> {total_per_crn} values per CRN "
          f"({first_arr.shape[:-1]} grid points x {len(species)} species)")
    print()

    # Summary statistics of non-NaN counts across all CRNs
    print("Non-NaN value count statistics across all CRNs:")
    print(f"  min    : {crns_df['n_non_nan'].min()}")
    print(f"  max    : {crns_df['n_non_nan'].max()}")
    print(f"  mean   : {crns_df['n_non_nan'].mean():.1f}")
    print(f"  median : {crns_df['n_non_nan'].median():.1f}")

    # -------------------------------------------------------------------------
    # 4. Inspect one specific CRN in detail
    # -------------------------------------------------------------------------

    if crn_index >= n_crns:
        print(f"\nRequested --crn_index {crn_index} is out of range "
              f"(0 .. {n_crns - 1}). Showing index 0 instead.")
        crn_index = 0

    row = crns_df.iloc[crn_index]

    print()
    print("=" * 60)
    print(f"DETAILED INSPECTION: CRN index {crn_index}")
    print("=" * 60)

    # Reactants for this CRN — an ordered list of species names.
    # The order defines which axis of final_conc corresponds to which species.
    reactants = list(row['reactants'])
    n_reactants = len(reactants)
    print(f"Reactants ({n_reactants}): {reactants}")
    print(f"Non-NaN values in final_conc: {row['n_non_nan']} / {total_per_crn}")

    # -------------------------------------------------------------------------
    # 4a. Kinetic rate constants
    #
    # kf and kb are 1-D arrays ordered by the `reactions` list from metadata.
    # We pair each reaction name with its forward and reverse rate.
    # -------------------------------------------------------------------------
    kf = bytes_to_array(row['kf'])   # shape: (n_reactions,)
    kb = bytes_to_array(row['kb'])   # shape: (n_reactions,)

    # Human-readable string: "r1,kf=0.12345,kb=0.67890,r2,..."
    k_string = ','.join(
        f"{r},{kf[i]:.6g},{kb[i]:.6g}"
        for i, r in enumerate(reactions)
    )
    print()
    print("Kinetic rate constants:")
    print(f"  {k_string}")

    # Also print as a table for readability
    print()
    print(f"  {'Reaction':<20}  {'kf':>14}  {'kb':>14}  {'reversible'}")
    print(f"  {'-'*20}  {'-'*14}  {'-'*14}  {'-'*10}")
    for i, r in enumerate(reactions):
        reversible = "yes" if (kf[i] > 0 and kb[i] > 0) else "no"
        print(f"  {r:<20}  {kf[i]:>14.6g}  {kb[i]:>14.6g}  {reversible}")

    # -------------------------------------------------------------------------
    # 4b. Initial concentration strings
    #
    # The concentration grid is the same for every axis and every CRN.
    # We enumerate all grid points for this CRN's reactants and format each
    # as "A,0.1,B,0.3" — i.e. name,value pairs for each reactant.
    # -------------------------------------------------------------------------
    import itertools

    final_conc_arr = bytes_to_array(row['final_conc'])
    # Shape is (num_c,)*n_reactants + (n_species,)

    print()
    print("Initial concentration grid points with non-NaN integrations:")
    print(f"  (format: reactant_name,concentration, ... -> non-NaN species count)")
    print()

    found = 0
    for grid_indices in itertools.product(range(len(conc_grid)),
                                          repeat=n_reactants):
        # Build the "A,0.1,B,0.3" string for this grid point
        init_str = ','.join(
            f"{reactants[k]},{conc_grid[grid_indices[k]]:.4g}"
            for k in range(n_reactants)
        )

        # Slice the final_conc array at this grid point to get the species vector
        # grid_indices is a tuple like (i, j, k) for 3 reactants;
        # appending slice(None) selects all species on the last axis.
        species_vector = final_conc_arr[grid_indices]  # shape: (n_species,)

        n_valid_here = int(np.sum(~np.isnan(species_vector)))

        if n_valid_here > 0:
            # Format final concentrations as "A,0.123456,B,0.654321,..."
            final_str = ','.join(
                f"{species[s]},{species_vector[s]:.6f}"
                for s in range(len(species))
                if not np.isnan(species_vector[s])
            )
            print(f"  init: {init_str}  ->  final: {final_str}")
            found += 1

    if found == 0:
        print("  (no successful integrations for this CRN)")

    # -------------------------------------------------------------------------
    # 5. Access pattern reminder
    #
    # Print a short code snippet showing how to access the arrays in a script.
    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("QUICK ACCESS REFERENCE")
    print("=" * 60)
    print("""
# Load
meta      = pd.read_parquet(meta_file).iloc[0]
crns_df   = pd.read_parquet(crns_file)
species   = list(meta['species'])
reactions = list(meta['reactions'])
conc_grid = bytes_to_array(meta['conc_grid'])

# Pick a CRN
row        = crns_df.iloc[crn_index]
reactants  = list(row['reactants'])
kf         = bytes_to_array(row['kf'])          # shape: (n_reactions,)
kb         = bytes_to_array(row['kb'])          # shape: (n_reactions,)
fc         = bytes_to_array(row['final_conc'])  # shape: (num_c,...,n_species)

# For 3 reactants: fc[i, j, k, s] is the final concentration of species[s]
# when reactants[0] started at conc_grid[i],
#      reactants[1] started at conc_grid[j],
#      reactants[2] started at conc_grid[k].
# NaN means that integration failed or flux was zero at that grid point.

# Get rate constant for a specific reaction by name
r_idx = reactions.index('my_reaction')
print(kf[r_idx], kb[r_idx])

# Get final concentration of a specific species at a specific grid point
s_idx = species.index('my_species')
print(fc[i, j, k, s_idx])   # 3-reactant example
""")


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Analyse Parquet files produced by nets_final_cons.py'
    )
    parser.add_argument('meta_file',  type=str,
                        help='Path to the *_meta.parquet file.')
    parser.add_argument('crns_file',  type=str,
                        help='Path to the *_crns.parquet file.')
    parser.add_argument('--crn_index', type=int, default=0,
                        help='0-based index of the CRN to inspect in detail '
                             '(default: 0).')
    args = parser.parse_args()

    analyze(args.meta_file, args.crns_file, args.crn_index)


if __name__ == "__main__":
    main()
