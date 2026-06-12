"""
Batch summary statistics across all meta/crns Parquet file pairs in a folder.

For each pair of files  <basename>_meta.parquet  +  <basename>_crns.parquet
the script computes delta = final_conc - init_conc for every species, grid
point, and CRN record, then averages the per-species statistics across all
species to produce one summary row per network.

Output CSV columns
------------------
    basename            : file base name (without _meta/_crns suffix)
    n_species           : number of species in the network
    n_reactions         : number of reactions in the network
    n_reactants         : number of reactant species per CRN (inferred from data)
    n_crns              : total CRN records in the file
    n_crns_valid        : CRN records with at least one non-NaN value
    mean_std            : mean across species of per-species std(delta)
    mean_mean           : mean across species of per-species mean(delta)
    mean_p5             : mean across species of per-species 5th percentile
    mean_p25            : mean across species of per-species 25th percentile
    mean_median         : mean across species of per-species median
    mean_p75            : mean across species of per-species 75th percentile
    mean_p95            : mean across species of per-species 95th percentile
    mean_frac_positive  : mean across species of fraction of grid points where
                          delta > 1e-8  (species was produced)
    mean_frac_negative  : mean across species of fraction of grid points where
                          delta < -1e-8 (species was consumed)
    mean_frac_zero      : mean across species of fraction of grid points where
                          |delta| <= 1e-8 (species did not change)

Usage
-----
    python batch_stats.py <folder> <output_csv> [--suffix_meta _meta.parquet]
                          [--suffix_crns _crns.parquet]

Arguments
---------
    folder        : directory containing the _meta.parquet and _crns.parquet files
    output_csv    : path for the output CSV file
    --suffix_meta : suffix identifying meta files (default: _meta.parquet)
    --suffix_crns : suffix identifying CRN files  (default: _crns.parquet)
"""

import io
import os
import sys
import argparse

import numpy as np
import pandas as pd


# =============================================================================
# Array deserialisation
# =============================================================================

def bytes_to_array(b):
    """Deserialise a numpy array stored as np.savez_compressed bytes."""
    return np.load(io.BytesIO(b))['arr']


# =============================================================================
# Per-network statistics  (same logic as stats_crns.py)
# =============================================================================

def stats_for_network(meta_path, crns_path):
    """
    Compute per-species delta statistics for one network and return a dict
    of scalar summary values (means across species).

    Returns None if the file pair cannot be processed (missing file, empty
    CRN table, etc.) so the caller can skip and continue.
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
        print(f"  ERROR reading meta {meta_path}: {e}", flush=True)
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
        print(f"  ERROR reading crns {crns_path}: {e}", flush=True)
        return None

    n_crns = len(crns_df)
    if n_crns == 0:
        print(f"  SKIP {crns_path}: no CRN records", flush=True)
        return None

    # ------------------------------------------------------------------
    # Infer n_reactants from the first row.
    # final_conc shape is (num_c,)*n_reactants + (n_species,)
    # so  len(shape) - 1  gives n_reactants.
    # ------------------------------------------------------------------
    try:
        first_arr   = bytes_to_array(crns_df.iloc[0]['final_conc'])
        n_reactants = first_arr.ndim - 1
    except Exception as e:
        print(f"  ERROR reading first final_conc in {crns_path}: {e}", flush=True)
        return None

    # ------------------------------------------------------------------
    # Count valid CRNs (at least one non-NaN value)
    # ------------------------------------------------------------------
    def count_non_nan(row):
        arr = bytes_to_array(row['final_conc'])
        return int(np.sum(~np.isnan(arr)))

    crns_df['n_non_nan'] = crns_df.apply(count_non_nan, axis=1)
    n_crns_valid = int((crns_df['n_non_nan'] > 0).sum())

    # ------------------------------------------------------------------
    # Accumulate delta values per species across all CRN records.
    # delta = final_conc - init_conc
    # For reactant species: init_conc = conc_grid value at that grid point.
    # For non-reactant species: init_conc = 0.0.
    # ------------------------------------------------------------------
    # deltas[s] : flat list of all valid (non-NaN) delta values for species[s]
    deltas = {sp: [] for sp in species}

    for _, row in crns_df.iterrows():
        reactants   = list(row['reactants'])
        final_conc  = bytes_to_array(row['final_conc'])
        # shape: (num_c,)*n_reactants + (n_species,)

        # Build initial concentration array with the same shape as final_conc.
        # Non-reactant species are always 0.0.
        # Reactant species k varies along axis k of the grid dimensions.
        init_conc_arr = np.zeros(final_conc.shape, dtype=np.float64)

        grid_shape = (num_c,) * n_reactants   # shape of grid axes only

        for k, sp in enumerate(reactants):
            s_idx = species.index(sp)

            # Reshape conc_grid to broadcast along axis k of the grid dimensions.
            # e.g. for k=1 with 3 reactants: reshape to (1, num_c, 1)
            reshape = [1] * n_reactants
            reshape[k] = num_c
            grid_vals = conc_grid.reshape(reshape)  # broadcastable along axis k

            # Broadcast to full grid shape and assign into species slice
            init_conc_arr[..., s_idx] = np.broadcast_to(grid_vals, grid_shape)

        # delta: NaN propagates from failed integrations — desired behaviour
        delta = final_conc - init_conc_arr

        # Collect per-species delta values, excluding NaN
        for s_idx, sp in enumerate(species):
            sp_delta = delta[..., s_idx].ravel()
            valid    = sp_delta[~np.isnan(sp_delta)]
            deltas[sp].extend(valid.tolist())

    # ------------------------------------------------------------------
    # Per-species statistics, then average across species
    # ------------------------------------------------------------------
    per_species_stats = []

    for sp in species:
        d = np.array(deltas[sp], dtype=np.float64)
        if len(d) == 0:
            # Species had no valid data at all — contribute NaN so it does
            # not silently distort the cross-species mean
            per_species_stats.append({
                'std'          : np.nan,
                'mean'         : np.nan,
                'p5'           : np.nan,
                'p25'          : np.nan,
                'median'       : np.nan,
                'p75'          : np.nan,
                'p95'          : np.nan,
                'frac_positive': np.nan,
                'frac_negative': np.nan,
                'frac_zero'    : np.nan,
            })
        else:
            per_species_stats.append({
                'std'          : float(np.std(d, ddof=1)),
                'mean'         : float(np.mean(d)),
                'p5'           : float(np.percentile(d, 5)),
                'p25'          : float(np.percentile(d, 25)),
                'median'       : float(np.median(d)),
                'p75'          : float(np.percentile(d, 75)),
                'p95'          : float(np.percentile(d, 95)),
                'frac_positive': float(np.mean(d >  1e-8)),
                'frac_negative': float(np.mean(d < -1e-8)),
                'frac_zero'    : float(np.mean(np.abs(d) <= 1e-8)),
            })

    ps = pd.DataFrame(per_species_stats)

    # np.nanmean ignores NaN entries so one species with no data does not
    # invalidate the whole network row
    def nanmean(col):
        return float(np.nanmean(ps[col]))

    return {
        'n_species'         : n_species,
        'n_reactions'       : n_reactions,
        'n_reactants'       : n_reactants,
        'n_crns'            : n_crns,
        'n_crns_valid'      : n_crns_valid,
        'mean_std'          : nanmean('std'),
        'mean_mean'         : nanmean('mean'),
        'mean_p5'           : nanmean('p5'),
        'mean_p25'          : nanmean('p25'),
        'mean_median'       : nanmean('median'),
        'mean_p75'          : nanmean('p75'),
        'mean_p95'          : nanmean('p95'),
        'mean_frac_positive': nanmean('frac_positive'),
        'mean_frac_negative': nanmean('frac_negative'),
        'mean_frac_zero'    : nanmean('frac_zero'),
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            'Compute batch summary statistics for all meta/crns Parquet '
            'pairs in a folder and write one CSV row per network.'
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
                        help='Suffix identifying CRN files '
                             '(default: _crns.parquet).')
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        raise NotADirectoryError(f"Folder not found: {args.folder}")

    # ------------------------------------------------------------------
    # Discover all meta files and pair them with their crns counterpart
    # ------------------------------------------------------------------
    all_files  = os.listdir(args.folder)
    meta_files = sorted(f for f in all_files if f.endswith(args.suffix_meta))

    if not meta_files:
        print(f"No files ending with '{args.suffix_meta}' found in {args.folder}")
        sys.exit(1)

    print(f"Found {len(meta_files)} meta file(s) in {args.folder}", flush=True)

    rows = []

    for meta_filename in meta_files:
        # Derive basename by stripping the meta suffix
        basename = meta_filename[: -len(args.suffix_meta)]

        meta_path = os.path.join(args.folder, meta_filename)
        crns_path = os.path.join(args.folder, basename + args.suffix_crns)

        # Skip if the paired crns file does not exist
        if not os.path.exists(crns_path):
            print(f"  SKIP {basename}: no matching crns file", flush=True)
            continue

        # print(f"  Processing {basename} ...", flush=True)

        result = stats_for_network(meta_path, crns_path)

        if result is None:
            # Error already printed inside stats_for_network
            continue

        # Prepend the basename so the row is self-identifying
        row = {'basename': basename}
        row.update(result)
        rows.append(row)

    if not rows:
        print("No networks were successfully processed. No output written.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Assemble and write the output CSV
    # ------------------------------------------------------------------
    out_df = pd.DataFrame(rows)

    # Enforce column order explicitly so the CSV is predictable
    col_order = [
        'basename',
        'n_species',
        'n_reactions',
        'n_reactants',
        'n_crns',
        'n_crns_valid',
        'mean_std',
        'mean_mean',
        'mean_p5',
        'mean_p25',
        'mean_median',
        'mean_p75',
        'mean_p95',
        'mean_frac_positive',
        'mean_frac_negative',
        'mean_frac_zero',
    ]
    out_df = out_df[col_order]

    out_df.to_csv(args.output_csv, index=False, float_format='%.6f')
    # print(f"\nWrote {len(out_df)} rows to {args.output_csv}", flush=True)
    # print(out_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
