"""
Test whether concentration changes (delta = final - init) are determined by
network topology / reactant choice rather than by kinetic rate constants.

Hypothesis
----------
If topology dominates, then for a fixed reactant combination, the distribution
of deltas across CRNs with DIFFERENT kinetic constants should be similar to
the distribution within a single CRN across its grid points.  In other words,
changing the rate constants should not dramatically shift where species end up.

If kinetics dominate, then different rate constant sets should produce
systematically different delta distributions even for the same reactants.

Approach
--------
For each unique reactant combination found in the crns file:

  1. Collect all CRN records that share that reactant combination
     (they differ only in kinetic constants).

  2. For each such CRN, compute the distribution of deltas across its
     grid points (the "within-CRN" distribution).

  3. Compute the distribution of deltas across ALL grid points of ALL
     CRNs in the group (the "across-CRN" distribution).

  4. For each species, compare:
       - std_within  : mean of per-CRN std(delta)  across the group
       - std_across  : std(delta) computed over all CRNs pooled together

     If topology dominates: std_across ≈ std_within
       (pooling CRNs doesn't add much extra spread — kinetics don't matter)
     If kinetics dominate:  std_across >> std_within
       (different rate constants push the system to systematically different
        outcomes, so pooling adds extra spread)

  5. Compute the coefficient of variation of the per-CRN means across the
     group:  cv_of_means = std(per_CRN mean) / |grand_mean|
     A high CV means different rate constant sets produce very different
     average outcomes for that species — strong kinetic dependence.
     A low CV means the average outcome is stable across rate constant sets.

  6. Run a Kruskal-Wallis test (non-parametric one-way ANOVA) across the
     per-CRN delta distributions.  A significant p-value means the CRNs
     in the group have statistically distinguishable distributions —
     i.e. kinetics do matter for this species in this reactant context.

Output CSV columns (one row per reactant_combination × species)
---------------------------------------------------------------
    reactants           : comma-separated reactant species names
    species             : the species being measured
    n_crns_in_group     : number of CRNs sharing this reactant combination
    n_grid_points       : grid points per CRN (num_c ^ n_reactants)
    grand_mean          : mean delta across all CRNs and grid points
    std_within          : mean of per-CRN std(delta) — typical within-CRN spread
    std_across          : std(delta) pooled across all CRNs — total spread
    ratio_across_within : std_across / std_within
                          close to 1.0 -> topology dominates
                          >> 1.0       -> kinetics add extra spread
    cv_of_means         : std of per-CRN means / |grand_mean|
                          low  -> kinetics don't shift the mean much
                          high -> kinetics strongly shift the mean
    kruskal_stat        : Kruskal-Wallis H statistic
    kruskal_p           : Kruskal-Wallis p-value
                          small p -> distributions differ across CRNs
                                     (kinetics matter)
                          large p -> distributions indistinguishable
                                     (topology dominates)

Usage
-----
    python kinetics_vs_topology.py <meta_file> <crns_file> <output_csv>
                                   [--min_crns N]

Arguments
---------
    meta_file   : path to the *_meta.parquet file
    crns_file   : path to the *_crns.parquet file
    output_csv  : path for the output CSV
    --min_crns  : minimum number of CRNs required in a group to include it
                  in the analysis (default: 10).  Groups smaller than this
                  are too small for meaningful statistical comparison.
"""

import io
import argparse

import numpy as np
import pandas as pd
from scipy.stats import kruskal


# =============================================================================
# Array deserialisation
# =============================================================================

def bytes_to_array(b):
    """Deserialise a numpy array stored as np.savez_compressed bytes."""
    return np.load(io.BytesIO(b))['arr']


# =============================================================================
# Main analysis
# =============================================================================

def analyze(meta_file, crns_file, output_csv, min_crns=10):

    # -------------------------------------------------------------------------
    # Load metadata
    # -------------------------------------------------------------------------
    meta      = pd.read_parquet(meta_file).iloc[0]
    species   = list(meta['species'])
    conc_grid = bytes_to_array(meta['conc_grid'])
    n_species = len(species)
    num_c     = len(conc_grid)

    # print(f"Species   : {species}", flush=True)
    # print(f"Conc grid : {conc_grid}", flush=True)

    # -------------------------------------------------------------------------
    # Load CRN records
    # -------------------------------------------------------------------------
    # print(f"Loading {crns_file} ...", flush=True)
    crns_df = pd.read_parquet(crns_file)
    n_crns  = len(crns_df)
    # print(f"Total CRN records: {n_crns}", flush=True)

    if n_crns == 0:
        print("No records — nothing to analyse.")
        return

    # -------------------------------------------------------------------------
    # Infer n_reactants from the first row
    # -------------------------------------------------------------------------
    first_arr   = bytes_to_array(crns_df.iloc[0]['final_conc'])
    n_reactants = first_arr.ndim - 1
    n_grid      = num_c ** n_reactants   # total grid points per CRN
    # print(f"n_reactants: {n_reactants},  grid points per CRN: {n_grid}", flush=True)

    # -------------------------------------------------------------------------
    # Convert reactants column to a hashable string key for grouping.
    # e.g. ['s1', 's3', 's5'] -> 's1,s3,s5'
    # This lets us use groupby without needing a tuple column.
    # -------------------------------------------------------------------------
    crns_df['reactants_key'] = crns_df['reactants'].apply(
        lambda r: ','.join(list(r))
    )

    groups = crns_df.groupby('reactants_key')
    # print(f"Unique reactant combinations: {len(groups)}", flush=True)

    # -------------------------------------------------------------------------
    # Pre-compute per-CRN delta arrays.
    #
    # For each CRN record we compute delta[grid_index, species_index] and
    # store it as a 2-D array of shape (n_grid, n_species).
    # We do this once here and cache it in a new column to avoid
    # deserialising the same bytes multiple times.
    # -------------------------------------------------------------------------
    # print("Computing delta arrays for all CRNs ...", flush=True)

    def compute_delta_flat(row):
        """
        Return delta as a 2-D numpy array of shape (n_grid, n_species).
        Rows are flattened grid points, columns are species.
        NaN where integration failed.
        """
        reactants  = list(row['reactants'])
        final_conc = bytes_to_array(row['final_conc'])
        # final_conc shape: (num_c,)*n_reactants + (n_species,)

        # Build the initial concentration array (same shape as final_conc).
        init_conc_arr = np.zeros(final_conc.shape, dtype=np.float64)
        grid_shape    = (num_c,) * n_reactants

        for k, sp in enumerate(reactants):
            s_idx  = species.index(sp)
            reshape = [1] * n_reactants
            reshape[k] = num_c
            grid_vals = conc_grid.reshape(reshape)
            init_conc_arr[..., s_idx] = np.broadcast_to(grid_vals, grid_shape)

        delta = final_conc - init_conc_arr
        # Flatten the grid axes, keep species axis last
        # Result shape: (n_grid, n_species)
        return delta.reshape(-1, n_species)

    # Store as a list column (each cell is a 2-D numpy array)
    crns_df['delta_flat'] = crns_df.apply(compute_delta_flat, axis=1)

    # -------------------------------------------------------------------------
    # Main analysis loop — one group per unique reactant combination
    # -------------------------------------------------------------------------
    rows = []

    for reactants_key, group in groups:

        n_in_group = len(group)

        # Skip groups that are too small for meaningful statistics
        if n_in_group < min_crns:
            print(f"  SKIP '{reactants_key}': only {n_in_group} CRNs "
                  f"(< min_crns={min_crns})", flush=True)
            continue

        # print(f"  Group '{reactants_key}': {n_in_group} CRNs", flush=True)

        # Collect all delta arrays for this group.
        # delta_list[i] is shape (n_grid, n_species) for the i-th CRN.
        delta_list = list(group['delta_flat'])

        # Stack into a 3-D array: shape (n_in_group, n_grid, n_species)
        # This lets us slice by species efficiently.
        # We use np.stack which requires all arrays to have the same shape,
        # which is guaranteed because n_grid = num_c^n_reactants is fixed.
        delta_3d = np.stack(delta_list, axis=0)
        # delta_3d[crn_idx, grid_idx, species_idx]

        # Analyse each species independently
        for s_idx, sp in enumerate(species):

            # Extract all delta values for this species across all CRNs:
            # shape (n_in_group, n_grid)
            d = delta_3d[:, :, s_idx]

            # ----------------------------------------------------------
            # Per-CRN statistics
            # Each row of d is one CRN's delta values across grid points.
            # ----------------------------------------------------------

            # Per-CRN mean: shape (n_in_group,)
            # np.nanmean ignores NaN (failed integrations)
            per_crn_mean = np.nanmean(d, axis=1)

            # Per-CRN std: shape (n_in_group,)
            # ddof=1 for sample std; if a CRN has only one valid point
            # this returns NaN, which nanmean below handles gracefully.
            per_crn_std  = np.nanstd(d, axis=1, ddof=1)

            # Mean of per-CRN std: the "typical within-CRN spread"
            # This answers: how much does delta vary across grid points
            # for a typical CRN?
            std_within = float(np.nanmean(per_crn_std))

            # ----------------------------------------------------------
            # Across-CRN statistics
            # Pool all delta values from all CRNs together.
            # ----------------------------------------------------------
            d_flat = d.ravel()
            d_valid = d_flat[~np.isnan(d_flat)]

            if len(d_valid) < 2:
                # Not enough data — skip this species in this group
                continue

            grand_mean  = float(np.mean(d_valid))
            std_across  = float(np.std(d_valid, ddof=1))

            # ----------------------------------------------------------
            # Ratio of across to within std.
            # If std_within ≈ 0 (all within-CRN deltas are identical)
            # the ratio is undefined; we store NaN.
            # ----------------------------------------------------------
            if std_within > 1e-12:
                ratio = std_across / std_within
            else:
                ratio = np.nan

            # ----------------------------------------------------------
            # Coefficient of variation of per-CRN means.
            # Measures how much the average outcome shifts when you
            # change the rate constants (for the same reactant set).
            # CV = std(per_crn_mean) / |grand_mean|
            # If grand_mean ≈ 0 the CV is undefined; store NaN.
            # ----------------------------------------------------------
            std_of_means = float(np.nanstd(per_crn_mean, ddof=1))
            if abs(grand_mean) > 1e-12:
                cv_of_means = std_of_means / abs(grand_mean)
            else:
                cv_of_means = np.nan

            # ----------------------------------------------------------
            # Kruskal-Wallis test across CRNs.
            # H0: all CRNs in the group have the same delta distribution.
            # We pass one array per CRN as a separate argument.
            # Requires at least 2 CRNs each with at least 1 valid value.
            # ----------------------------------------------------------
            kw_samples = [
                d[i][~np.isnan(d[i])]
                for i in range(n_in_group)
                if np.sum(~np.isnan(d[i])) >= 1
            ]

            if len(kw_samples) >= 2:
                try:
                    kw_stat, kw_p = kruskal(*kw_samples)
                except ValueError:
                    # kruskal raises ValueError if all values are identical
                    kw_stat, kw_p = np.nan, np.nan
            else:
                kw_stat, kw_p = np.nan, np.nan

            rows.append({
                'reactants'          : reactants_key,
                'species'            : sp,
                'n_crns_in_group'    : n_in_group,
                'n_grid_points'      : n_grid,
                'grand_mean'         : grand_mean,
                'std_within'         : std_within,
                'std_across'         : std_across,
                'ratio_across_within': ratio,
                'cv_of_means'        : cv_of_means,
                'kruskal_stat'       : kw_stat,
                'kruskal_p'          : kw_p,
            })

    # -------------------------------------------------------------------------
    # Write output
    # -------------------------------------------------------------------------
    if not rows:
        print("No groups met the minimum CRN threshold — no output written.")
        return

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_csv, index=False, float_format='%.6g')
    # print(f"\nWrote {len(out_df)} rows to {output_csv}", flush=True)

    # -------------------------------------------------------------------------
    # Print a quick summary to the terminal
    # -------------------------------------------------------------------------
    # print("\n--- Summary across all reactant groups and species ---", flush=True)

    # Fraction of rows where Kruskal-Wallis p < 0.05.
    # We must exclude NaN p-values from BOTH numerator and denominator.
    # Using sig.mean() directly would divide by the total row count
    # including NaN rows, deflating the fraction incorrectly.
    valid_p    = out_df['kruskal_p'].dropna()
    n_sig      = int((valid_p < 0.05).sum())
    n_valid    = len(valid_p)
    frac_sig   = n_sig / n_valid if n_valid > 0 else float('nan')
    print(f"Rows with Kruskal p < 0.05 : "
          f"{n_sig} / {n_valid}  "
          f"({100*frac_sig:.1f}%)")

    # Mean ratio across/within
    print(f"Mean ratio_across_within   : "
          f"{out_df['ratio_across_within'].mean():.3f}")
    print(f"  (1.0 = topology dominates, >>1.0 = kinetics add spread)")

    # Mean CV of means
    print(f"Mean cv_of_means           : "
          f"{out_df['cv_of_means'].mean():.3f}")
    print(f"  (low = kinetics don't shift mean, high = kinetics shift mean)")

    # Per-species summary
    # print("\nPer-species mean ratio_across_within:")
    sp_ratio = out_df.groupby('species')['ratio_across_within'].mean()
    # print(sp_ratio.to_string())


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            'Test whether delta distributions depend on kinetic constants '
            'or on network topology / reactant choice.'
        )
    )
    parser.add_argument('meta_file',  type=str,
                        help='Path to the *_meta.parquet file.')
    parser.add_argument('crns_file',  type=str,
                        help='Path to the *_crns.parquet file.')
    parser.add_argument('output_csv', type=str,
                        help='Path for the output CSV file.')
    parser.add_argument('--min_crns', type=int, default=10,
                        help='Minimum CRNs per reactant group to include '
                             '(default: 10).')
    args = parser.parse_args()

    analyze(args.meta_file, args.crns_file, args.output_csv, args.min_crns)


if __name__ == "__main__":
    main()
