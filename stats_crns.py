"""
Summary statistics: how final concentrations differ from initial concentrations,
computed across all CRN records in a parquet file pair.

For every species and every CRN record we compute, at each grid point where
integration succeeded (non-NaN):

    delta = final_conc - init_conc

where init_conc for a non-reactant species is always 0.0, and for a reactant
species is the grid value at that point.

We then aggregate delta across all grid points and all CRN records to produce
per-species summary statistics.

Usage
-----
    python stats_crns.py <meta_file> <crns_file> [--output csv_file]

Arguments
---------
    meta_file  : path to the *_meta.parquet file
    crns_file  : path to the *_crns.parquet file
    --output   : optional path to write the summary table as a CSV file
"""

import io
import sys
import argparse
import numpy as np
import pandas as pd


# =============================================================================
# Array deserialisation (mirrors array_to_bytes in nets_final_cons_df.py)
# =============================================================================

def bytes_to_array(b):
    """Deserialise a numpy array stored as np.savez_compressed bytes."""
    return np.load(io.BytesIO(b))['arr']


# =============================================================================
# Main
# =============================================================================

def compute_stats(meta_file, crns_file, output_csv=None):

    # -------------------------------------------------------------------------
    # Load metadata
    # -------------------------------------------------------------------------
    meta      = pd.read_parquet(meta_file).iloc[0]
    species   = list(meta['species'])       # ordered species names
    reactions = list(meta['reactions'])     # ordered reaction names (not used here)
    conc_grid = bytes_to_array(meta['conc_grid'])  # 1-D grid, e.g. [0.1,0.3,0.5,0.7,0.9]

    n_species = len(species)
    num_c     = len(conc_grid)

    print(f"Species   : {species}")
    print(f"Conc grid : {conc_grid}")
    print(f"Loading CRN records from {crns_file} ...", flush=True)

    crns_df = pd.read_parquet(crns_file)
    n_crns  = len(crns_df)
    print(f"Total CRN records: {n_crns}")

    # -------------------------------------------------------------------------
    # Accumulators — one list of delta values per species.
    #
    # We keep raw delta values (not just running sums) so we can compute
    # exact median, percentiles, and std without numerical issues from
    # online algorithms.  Memory cost: n_crns * num_c^n_reactants * n_species
    # float64 values.  For 197 CRNs with 5 grid points and 6 species that is
    # 197 * 5 * 6 = 5910 values — trivially small.  For larger files this
    # could grow; if memory becomes a concern switch to online accumulators.
    # -------------------------------------------------------------------------
    # deltas[s] will hold a flat list of all (final - init) values for species[s]
    # across every non-NaN grid point of every CRN.
    deltas = {sp: [] for sp in species}

    # -------------------------------------------------------------------------
    # Iterate over CRN records
    # -------------------------------------------------------------------------
    for row_idx, row in crns_df.iterrows():

        reactants = list(row['reactants'])   # e.g. ['s1'] or ['s1','s2','s3']
        n_reactants = len(reactants)

        # final_conc shape: (num_c,)*n_reactants + (n_species,)
        final_conc = bytes_to_array(row['final_conc'])

        # Build the initial concentration array with the same shape as final_conc.
        # For non-reactant species, initial concentration is always 0.0.
        # For reactant species k, the initial concentration along axis k is
        # conc_grid[grid_index[k]].
        #
        # We construct init_conc_arr by broadcasting:
        # For each reactant axis k, create a 1-D array of shape (num_c,) and
        # reshape it so it broadcasts correctly across all axes of final_conc.
        #
        # Example for 2 reactants (A at axis 0, B at axis 1), 3 species:
        #   final_conc shape: (5, 5, 3)
        #   init for A: conc_grid reshaped to (5, 1, 1), broadcast -> (5, 5, 3)
        #                but only nonzero in the A slice of the last axis
        #   init for B: conc_grid reshaped to (1, 5, 1), broadcast -> (5, 5, 3)
        #                but only nonzero in the B slice of the last axis
        #
        # We initialise the full init array to zero and fill in each reactant's
        # axis by indexing the last (species) dimension.

        # Shape of the grid part only: (num_c,)*n_reactants
        grid_shape = (num_c,) * n_reactants

        # Full initial concentration array, same shape as final_conc
        init_conc_arr = np.zeros(final_conc.shape, dtype=np.float64)

        for k, sp in enumerate(reactants):
            s_idx = species.index(sp)   # position of this species in the last axis

            # Reshape conc_grid to broadcast along axis k of the grid dimensions.
            # All other grid axes get size 1 (broadcast), the species axis also
            # gets size 1 then we index it explicitly below.
            #
            # Target shape for broadcasting into the grid axes: (num_c,)*n_reactants
            # We want conc_grid to vary along axis k and be constant elsewhere.
            reshape = [1] * n_reactants
            reshape[k] = num_c          # vary along axis k
            # reshape is now e.g. [5, 1, 1] for k=0 with 3 reactants

            grid_vals = conc_grid.reshape(reshape)  # shape: e.g. (5, 1, 1)

            # Broadcast to the full grid shape, then assign into the species slice.
            # np.broadcast_to gives a read-only view; we copy into init_conc_arr.
            init_conc_arr[..., s_idx] = np.broadcast_to(grid_vals, grid_shape)

        # delta[i,j,...,s] = final_conc[i,j,...,s] - init_conc_arr[i,j,...,s]
        # NaN in final_conc propagates through subtraction, which is what we want:
        # failed grid points stay NaN and are excluded from statistics below.
        delta = final_conc - init_conc_arr

        # Collect delta values per species, excluding NaN
        for s_idx, sp in enumerate(species):
            # Extract the 1-D array of delta values for this species across all
            # grid points in this CRN.  Shape: (num_c,)*n_reactants flattened.
            sp_delta = delta[..., s_idx].ravel()     # flatten grid axes
            valid    = sp_delta[~np.isnan(sp_delta)] # drop NaN (failed integrations)
            deltas[sp].extend(valid.tolist())

    # -------------------------------------------------------------------------
    # Compute per-species statistics
    # -------------------------------------------------------------------------
    rows = []
    for sp in species:
        d = np.array(deltas[sp], dtype=np.float64)
        n = len(d)

        if n == 0:
            # No valid data for this species at all
            rows.append({
                'species'  : sp,
                'n_values' : 0,
                'mean'     : np.nan,
                'std'      : np.nan,
                'min'      : np.nan,
                'p5'       : np.nan,
                'p25'      : np.nan,
                'median'   : np.nan,
                'p75'      : np.nan,
                'p95'      : np.nan,
                'max'      : np.nan,
                'frac_positive': np.nan,  # fraction of points where species increased
                'frac_negative': np.nan,  # fraction of points where species decreased
                'frac_zero'    : np.nan,  # fraction of points with no change
            })
        else:
            rows.append({
                'species'      : sp,
                # Total number of (CRN, grid_point) pairs contributing
                'n_values'     : n,
                # Central tendency
                'mean'         : float(np.mean(d)),
                'std'          : float(np.std(d, ddof=1)),
                # Distribution shape
                'min'          : float(np.min(d)),
                'p5'           : float(np.percentile(d, 5)),
                'p25'          : float(np.percentile(d, 25)),
                'median'       : float(np.median(d)),
                'p75'          : float(np.percentile(d, 75)),
                'p95'          : float(np.percentile(d, 95)),
                'max'          : float(np.max(d)),
                # Direction of change: how often does the species go up / down / flat
                # Threshold 1e-8 matches the zero-clamping in nets_final_cons_df.py
                'frac_positive': float(np.mean(d >  1e-8)),
                'frac_negative': float(np.mean(d < -1e-8)),
                'frac_zero'    : float(np.mean(np.abs(d) <= 1e-8)),
            })

    stats_df = pd.DataFrame(rows).set_index('species')

    # -------------------------------------------------------------------------
    # Print results
    # -------------------------------------------------------------------------
    print()
    print("=" * 70)
    print("PER-SPECIES SUMMARY:  delta = final_conc - init_conc")
    print("(init_conc is the grid value for reactant species, 0.0 for others)")
    print("=" * 70)

    # Print in two blocks for readability

    print()
    print("Central tendency and spread:")
    print(
        stats_df[['n_values','mean','std','min','median','max']]
        .to_string(float_format=lambda x: f"{x:10.5f}")
    )

    print()
    print("Percentiles:")
    print(
        stats_df[['p5','p25','median','p75','p95']]
        .to_string(float_format=lambda x: f"{x:10.5f}")
    )

    print()
    print("Direction of change (fraction of grid points):")
    print(
        stats_df[['frac_positive','frac_negative','frac_zero']]
        .to_string(float_format=lambda x: f"{x:8.4f}")
    )

    # -------------------------------------------------------------------------
    # Optionally save to CSV
    # -------------------------------------------------------------------------
    if output_csv:
        stats_df.to_csv(output_csv)
        print(f"\nSummary table written to {output_csv}")

    return stats_df


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Per-species summary statistics of final vs initial '
                    'concentrations across all CRN records.'
    )
    parser.add_argument('meta_file', type=str,
                        help='Path to the *_meta.parquet file.')
    parser.add_argument('crns_file', type=str,
                        help='Path to the *_crns.parquet file.')
    parser.add_argument('--output',  type=str, default=None,
                        help='Optional path to write the summary table as CSV.')
    args = parser.parse_args()

    compute_stats(args.meta_file, args.crns_file, args.output)


if __name__ == "__main__":
    main()
