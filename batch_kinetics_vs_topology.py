"""
Batch version of kinetics_vs_topology.py.

For every meta/crns Parquet file pair in a folder, computes the three
summary statistics that test whether delta distributions are determined
by network topology or by kinetic rate constants:

    - fraction of (reactant_group x species) rows with Kruskal-Wallis p < 0.05
    - mean ratio_across_within across all rows
    - mean cv_of_means across all rows (NaN entries excluded)

Writes one CSV row per network file pair.

Output CSV columns
------------------
    basename            : file base name (without _meta/_crns suffix)
    n_species           : number of species
    n_reactions         : number of reactions
    n_reactants         : number of reactant species per CRN
    n_crns              : total CRN records in the file
    n_groups_analysed   : number of reactant groups that met min_crns threshold
    n_rows              : total (group x species) rows analysed
    frac_kruskal_sig    : fraction of rows with Kruskal-Wallis p < 0.05
                          (0 = topology dominates, 1 = kinetics dominate)
    mean_ratio          : mean ratio_across_within across all rows
                          (close to 1.0 = topology dominates,
                           >> 1.0 = kinetics add extra spread)
    mean_cv             : mean cv_of_means across all rows (NaN excluded)
                          (low = kinetics do not shift mean,
                           high = kinetics strongly shift mean)

Usage
-----
    python batch_kinetics_vs_topology.py <folder> <output_csv>
                                         [--suffix_meta _meta.parquet]
                                         [--suffix_crns _crns.parquet]
                                         [--min_crns N]
"""

import io
import os
import sys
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
# Per-network analysis
# =============================================================================

def analyze_network(meta_path, crns_path, min_crns):
    """
    Run the kinetics-vs-topology analysis for one file pair.

    Returns a dict of scalar summary values, or None if the file pair
    cannot be processed.
    """

    # ------------------------------------------------------------------
    # Load metadata
    # ------------------------------------------------------------------
    try:
        meta      = pd.read_parquet(meta_path).iloc[0]
        species   = list(meta['species'])
        reactions = list(meta['reactions'])
        conc_grid = bytes_to_array(meta['conc_grid'])
    except Exception as e:
        print(f"    ERROR reading meta {meta_path}: {e}", flush=True)
        return None

    n_species   = len(species)
    n_reactions = len(reactions)
    num_c       = len(conc_grid)

    # ------------------------------------------------------------------
    # Load CRN records
    # ------------------------------------------------------------------
    try:
        crns_df = pd.read_parquet(crns_path)
    except Exception as e:
        print(f"    ERROR reading crns {crns_path}: {e}", flush=True)
        return None

    n_crns = len(crns_df)
    if n_crns == 0:
        print(f"    SKIP: no CRN records", flush=True)
        return None

    # ------------------------------------------------------------------
    # Infer n_reactants from the shape of the first final_conc array.
    # Shape is (num_c,)*n_reactants + (n_species,), so ndim - 1 gives
    # n_reactants.
    # ------------------------------------------------------------------
    try:
        first_arr   = bytes_to_array(crns_df.iloc[0]['final_conc'])
        n_reactants = first_arr.ndim - 1
        n_grid      = num_c ** n_reactants
    except Exception as e:
        print(f"    ERROR reading first final_conc: {e}", flush=True)
        return None

    # ------------------------------------------------------------------
    # Pre-compute flat delta arrays for every CRN record.
    #
    # For each CRN we subtract the initial concentration array from the
    # final concentration array to get delta.  Non-reactant species have
    # init_conc = 0.0; reactant species k has init_conc = conc_grid value
    # along axis k of the grid dimensions.
    #
    # We flatten the grid axes so the result per CRN is a 2-D array of
    # shape (n_grid, n_species), making it easy to stack and slice later.
    # ------------------------------------------------------------------
    def compute_delta_flat(row):
        reactants  = list(row['reactants'])
        final_conc = bytes_to_array(row['final_conc'])

        init_conc_arr = np.zeros(final_conc.shape, dtype=np.float64)
        grid_shape    = (num_c,) * n_reactants

        for k, sp in enumerate(reactants):
            s_idx   = species.index(sp)
            # Reshape conc_grid so it broadcasts along axis k only
            reshape = [1] * n_reactants
            reshape[k] = num_c
            grid_vals = conc_grid.reshape(reshape)
            init_conc_arr[..., s_idx] = np.broadcast_to(grid_vals, grid_shape)

        delta = final_conc - init_conc_arr
        # Flatten grid axes; keep species on last axis
        return delta.reshape(-1, n_species)

    crns_df['delta_flat'] = crns_df.apply(compute_delta_flat, axis=1)

    # ------------------------------------------------------------------
    # Group CRNs by reactant combination.
    # CRNs in the same group share the same reactant species but have
    # different kinetic rate constants — this is exactly the comparison
    # we want to make.
    # ------------------------------------------------------------------
    crns_df['reactants_key'] = crns_df['reactants'].apply(
        lambda r: ','.join(list(r))
    )
    groups = crns_df.groupby('reactants_key')

    # Accumulators for the three summary statistics across all
    # (group x species) rows in this network file
    all_kruskal_p = []   # one p-value per (group x species) row
    all_ratios    = []   # one ratio_across_within per row
    all_cvs       = []   # one cv_of_means per row (NaN possible)
    n_groups_analysed = 0

    for reactants_key, group in groups:

        n_in_group = len(group)

        # Skip groups too small for meaningful statistics
        if n_in_group < min_crns:
            continue

        n_groups_analysed += 1

        # Stack delta arrays: shape (n_in_group, n_grid, n_species)
        delta_3d = np.stack(list(group['delta_flat']), axis=0)

        for s_idx in range(n_species):

            # All delta values for this species: shape (n_in_group, n_grid)
            d = delta_3d[:, :, s_idx]

            # Pool all valid values across all CRNs in the group
            d_flat  = d.ravel()
            d_valid = d_flat[~np.isnan(d_flat)]
            if len(d_valid) < 2:
                continue

            grand_mean = float(np.mean(d_valid))
            std_across = float(np.std(d_valid, ddof=1))

            # Per-CRN statistics across grid points
            per_crn_mean = np.nanmean(d, axis=1)          # shape (n_in_group,)
            per_crn_std  = np.nanstd(d, axis=1, ddof=1)   # shape (n_in_group,)
            std_within   = float(np.nanmean(per_crn_std))

            # ratio_across_within:
            #   std of pooled deltas / mean of per-CRN stds
            #   close to 1.0 -> topology dominates (changing kinetics adds
            #                    no extra spread beyond within-CRN variation)
            #   >> 1.0       -> kinetics dominate (different rate constants
            #                    push the system to systematically different
            #                    regions)
            if std_within > 1e-12:
                ratio = std_across / std_within
            else:
                ratio = np.nan
            all_ratios.append(ratio)

            # cv_of_means:
            #   std of per-CRN means / |grand mean|
            #   measures whether changing kinetics shifts the average outcome
            std_of_means = float(np.nanstd(per_crn_mean, ddof=1))
            if abs(grand_mean) > 1e-12:
                cv = std_of_means / abs(grand_mean)
            else:
                cv = np.nan
            all_cvs.append(cv)

            # Kruskal-Wallis test:
            #   H0: all CRNs in the group have the same delta distribution.
            #   Small p -> distributions differ across kinetic sets
            #              (kinetics matter for this species/reactant combo)
            #   Large p -> distributions indistinguishable
            #              (topology dominates)
            kw_samples = [
                d[i][~np.isnan(d[i])]
                for i in range(n_in_group)
                if np.sum(~np.isnan(d[i])) >= 1
            ]
            if len(kw_samples) >= 2:
                try:
                    _, kw_p = kruskal(*kw_samples)
                except ValueError:
                    # Raised when all values are identical
                    kw_p = np.nan
            else:
                kw_p = np.nan
            all_kruskal_p.append(kw_p)

    # ------------------------------------------------------------------
    # Aggregate to scalar summaries for this network
    # ------------------------------------------------------------------
    n_rows = len(all_kruskal_p)
    if n_rows == 0:
        print(f"    SKIP: no groups met min_crns={min_crns}", flush=True)
        return None

    p_arr     = np.array(all_kruskal_p, dtype=np.float64)
    ratio_arr = np.array(all_ratios,    dtype=np.float64)
    cv_arr    = np.array(all_cvs,       dtype=np.float64)

    valid_p      = p_arr[~np.isnan(p_arr)]
    frac_sig     = float(np.mean(valid_p < 0.05)) if len(valid_p) > 0 else np.nan
    mean_ratio   = float(np.nanmean(ratio_arr))
    mean_cv      = float(np.nanmean(cv_arr))

    return {
        'n_species'        : n_species,
        'n_reactions'      : n_reactions,
        'n_reactants'      : n_reactants,
        'n_crns'           : n_crns,
        'n_groups_analysed': n_groups_analysed,
        'n_rows'           : n_rows,
        'frac_kruskal_sig' : frac_sig,
        'mean_ratio'       : mean_ratio,
        'mean_cv'          : mean_cv,
    }


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            'Batch kinetics-vs-topology analysis for all meta/crns Parquet '
            'pairs in a folder.  Writes one CSV row per network.'
        )
    )
    parser.add_argument('folder',     type=str,
                        help='Directory containing the Parquet file pairs.')
    parser.add_argument('output_csv', type=str,
                        help='Path for the output CSV file.')
    parser.add_argument('--suffix_meta', type=str, default='_meta.parquet',
                        help='Suffix identifying metadata files '
                             '(default: _meta.parquet).')
    parser.add_argument('--suffix_crns', type=str, default='_crns.parquet',
                        help='Suffix identifying CRN record files '
                             '(default: _crns.parquet).')
    parser.add_argument('--min_crns', type=int, default=10,
                        help='Minimum CRNs per reactant group to include '
                             'in the analysis (default: 10).')
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        raise NotADirectoryError(f"Folder not found: {args.folder}")

    all_files  = os.listdir(args.folder)
    meta_files = sorted(f for f in all_files if f.endswith(args.suffix_meta))

    if not meta_files:
        print(f"No files ending with '{args.suffix_meta}' found in {args.folder}")
        sys.exit(1)

    # print(f"Found {len(meta_files)} meta file(s) in {args.folder}", flush=True)

    rows = []

    for meta_filename in meta_files:
        basename  = meta_filename[: -len(args.suffix_meta)]
        meta_path = os.path.join(args.folder, meta_filename)
        crns_path = os.path.join(args.folder, basename + args.suffix_crns)

        if not os.path.exists(crns_path):
            print(f"  SKIP {basename}: no matching crns file", flush=True)
            continue

        # print(f"  Processing {basename} ...", flush=True)

        result = analyze_network(meta_path, crns_path, args.min_crns)
        if result is None:
            continue

        row = {'basename': basename}
        row.update(result)
        rows.append(row)

    if not rows:
        print("No networks were successfully processed. No output written.")
        sys.exit(1)

    col_order = [
        'basename',
        'n_species',
        'n_reactions',
        'n_reactants',
        'n_crns',
        'n_groups_analysed',
        'n_rows',
        'frac_kruskal_sig',
        'mean_ratio',
        'mean_cv',
    ]

    out_df = pd.DataFrame(rows)[col_order]
    out_df.to_csv(args.output_csv, index=False, float_format='%.6f')

    # print(f"\nWrote {len(out_df)} rows to {args.output_csv}", flush=True)
    # print(out_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
