"""
Analyze yields for one CRN record from a yields parquet file.

For a given CRN this script reports:
  1. Per-species yield statistics across all grid points.
  2. Whether the CRN is switchable:
       - At each grid point, identify the dominant product (species with
         the highest finite yield, i.e. max yield > 0).
       - If the dominant product is the same at every grid point:
           NOT switchable.
       - If the dominant product changes across grid points:
           SWITCHABLE — report how many distinct dominant products appear
           and which species they are.
  3. For switchable CRNs: a breakdown of how many grid points each
     species is dominant at.

Dominant product definition
---------------------------
At a given grid point, a species is a candidate dominant product if its
yield is finite (not NaN) and positive (max_delta > 0, i.e. it is
actually producible).  The dominant product is the candidate with the
highest yield.  If no species has a positive finite yield at a grid
point, that point is marked as "no dominant product" and excluded from
the switchability analysis.

Usage
-----
    python analyze_ylds.py [-h] [--crn_index CRN_INDEX] meta_file ylds_file

Arguments
---------
    meta_file       : path to the *_meta.parquet file
    ylds_file       : path to the yields .parquet file produced by
                      compute_yields.py
    --crn_index N   : 0-based row index of the CRN to inspect (default 0)
"""

import io
import sys
import argparse
import itertools

import numpy as np
import pandas as pd


# =============================================================================
# Array deserialisation
# =============================================================================

def bytes_to_array(b):
    """Deserialise a numpy array stored as np.savez_compressed bytes."""
    return np.load(io.BytesIO(b))['arr']


# =============================================================================
# Analysis helpers
# =============================================================================

def dominant_product_map(yield_arr, species):
    """
    For every grid point in yield_arr determine the dominant product.

    Parameters
    ----------
    yield_arr : np.ndarray, shape (num_c,)*n_reactants + (n_species,)
    species   : list of str, length n_species

    Returns
    -------
    dominant : np.ndarray of int, shape (num_c,)*n_reactants
        Index into `species` of the dominant product at each grid point.
        -1 where no species has a positive finite yield.
    valid_mask : np.ndarray of bool, same shape
        True where at least one species has a positive finite yield.
    """
    n_species = len(species)
    grid_shape = yield_arr.shape[:-1]   # all axes except species

    # Replace NaN and non-positive yields with -inf so np.argmax
    # never picks them as dominant.
    # Shape: same as yield_arr
    y = yield_arr.copy()
    y[~np.isfinite(y)] = -np.inf   # NaN and inf -> -inf
    y[y <= 0]          = -np.inf   # non-positive -> -inf

    # argmax over the last (species) axis gives the index of the highest yield
    # at each grid point.  shape: grid_shape
    dominant = np.argmax(y, axis=-1)

    # A grid point is valid only if at least one species had a positive
    # finite yield.  If every species was -inf, argmax returns 0 (arbitrary)
    # but we mark it invalid.
    valid_mask = np.any(y > -np.inf, axis=-1)

    # Set invalid grid points to -1 sentinel
    dominant = np.where(valid_mask, dominant, -1)

    return dominant, valid_mask


def yield_statistics(yield_arr, species):
    """
    Compute per-species yield statistics across all grid points.

    Only finite, positive yields are included (NaN and non-positive
    values mean the species is not a product at that grid point).

    Returns a DataFrame with one row per species.
    """
    rows = []
    for s_idx, sp in enumerate(species):
        # Extract all yield values for this species across all grid points
        vals = yield_arr[..., s_idx].ravel()
        # Keep only finite positive yields
        valid = vals[np.isfinite(vals) & (vals > 0)]
        n = len(valid)
        if n == 0:
            rows.append({
                'species'         : sp,
                'n_valid_points'  : 0,
                'mean_yield'      : np.nan,
                'std_yield'       : np.nan,
                'min_yield'       : np.nan,
                'p25_yield'       : np.nan,
                'median_yield'    : np.nan,
                'p75_yield'       : np.nan,
                'max_yield'       : np.nan,
                'frac_yield_gt_half': np.nan,
            })
        else:
            rows.append({
                'species'         : sp,
                # Number of grid points where this species is a product
                'n_valid_points'  : n,
                'mean_yield'      : float(np.mean(valid)),
                'std_yield'       : float(np.std(valid, ddof=1)) if n > 1 else np.nan,
                'min_yield'       : float(np.min(valid)),
                'p25_yield'       : float(np.percentile(valid, 25)),
                'median_yield'    : float(np.median(valid)),
                'p75_yield'       : float(np.percentile(valid, 75)),
                'max_yield'       : float(np.max(valid)),
                # Fraction of valid grid points where yield exceeds 0.5
                # (useful threshold: more than half of theoretical maximum achieved)
                'frac_yield_gt_half': float(np.mean(valid > 0.5)),
            })
    return pd.DataFrame(rows).set_index('species')


def switchability_analysis(dominant, valid_mask, species, reactants, conc_grid):
    """
    Determine whether a CRN is switchable and report the switching pattern.

    Parameters
    ----------
    dominant   : np.ndarray of int, shape (num_c,)*n_reactants
                 Species index of dominant product at each grid point (-1 if none)
    valid_mask : np.ndarray of bool, same shape
    species    : list of str
    reactants  : list of str
    conc_grid  : 1-D np.ndarray

    Returns
    -------
    result : dict with keys:
        switchable          : bool
        n_dominant_species  : int   number of distinct dominant species seen
        dominant_species    : list[str]  which species were ever dominant
        n_valid_points      : int   grid points with at least one valid product
        dominant_counts     : dict {species_name: count}
                              how many grid points each species dominated
        switching_detail    : list of (init_conc_str, dominant_species_name)
                              only populated if switchable, shows every
                              grid point's dominant product for inspection
    """
    # Grid points where at least one species is a valid product
    n_valid = int(np.sum(valid_mask))

    if n_valid == 0:
        return {
            'switchable'        : False,
            'n_dominant_species': 0,
            'dominant_species'  : [],
            'n_valid_points'    : 0,
            'dominant_counts'   : {},
            'switching_detail'  : [],
        }

    # Collect the set of dominant species indices seen across valid points
    valid_dominant_indices = dominant[valid_mask]   # 1-D array of species indices
    unique_dominant = sorted(set(valid_dominant_indices.tolist()))
    dominant_species_names = [species[i] for i in unique_dominant]

    # Count how many grid points each species dominated
    dominant_counts = {
        species[i]: int(np.sum(valid_dominant_indices == i))
        for i in unique_dominant
    }

    switchable = len(unique_dominant) > 1

    # Build a per-grid-point detail list for inspection
    # Format: "reactant1,val1,reactant2,val2,..." -> dominant species name
    n_reactants = len(reactants)
    num_c       = len(conc_grid)
    switching_detail = []

    for grid_indices in itertools.product(range(num_c), repeat=n_reactants):
        if not valid_mask[grid_indices]:
            continue
        dom_idx  = dominant[grid_indices]
        dom_name = species[dom_idx]
        init_str = ','.join(
            f"{reactants[k]},{conc_grid[grid_indices[k]]:.4g}"
            for k in range(n_reactants)
        )
        switching_detail.append((init_str, dom_name))

    return {
        'switchable'        : switchable,
        'n_dominant_species': len(unique_dominant),
        'dominant_species'  : dominant_species_names,
        'n_valid_points'    : n_valid,
        'dominant_counts'   : dominant_counts,
        'switching_detail'  : switching_detail,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Analyze yields and switchability for one CRN record.'
    )
    parser.add_argument('meta_file',  type=str,
                        help='Path to the *_meta.parquet file.')
    parser.add_argument('ylds_file',  type=str,
                        help='Path to the yields .parquet file.')
    parser.add_argument('--crn_index', type=int, default=0,
                        help='0-based index of the CRN to inspect (default 0).')
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load metadata
    # -------------------------------------------------------------------------
    meta      = pd.read_parquet(args.meta_file).iloc[0]
    species   = list(meta['species'])
    conc_grid = bytes_to_array(meta['conc_grid'])
    reactions = list(meta['reactions'])

    print("=" * 60)
    print("METADATA")
    print("=" * 60)
    print(f"Species   ({len(species)}): {species}")
    print(f"Reactions ({len(reactions)}): {reactions}")
    print(f"Conc grid ({len(conc_grid)} points): {conc_grid}")

    # -------------------------------------------------------------------------
    # Load yields file
    # -------------------------------------------------------------------------
    ylds_df   = pd.read_parquet(args.ylds_file)
    n_crns    = len(ylds_df)

    print()
    print("=" * 60)
    print(f"YIELDS FILE: {n_crns} CRN records")
    print("=" * 60)

    if n_crns == 0:
        print("No records.")
        sys.exit(0)

    crn_index = args.crn_index
    if crn_index >= n_crns:
        print(f"Requested --crn_index {crn_index} out of range "
              f"(0..{n_crns-1}). Using 0.", flush=True)
        crn_index = 0

    row = ylds_df.iloc[crn_index]

    # -------------------------------------------------------------------------
    # Unpack CRN data
    # -------------------------------------------------------------------------
    reactants  = list(row['reactants'])
    n_reactants = len(reactants)
    kf = bytes_to_array(row['kf'])
    kb = bytes_to_array(row['kb'])

    # yields array: shape (num_c,)*n_reactants + (n_species,)
    yield_arr  = bytes_to_array(row['yields'])
    grid_shape = yield_arr.shape[:-1]
    n_grid     = int(np.prod(grid_shape))

    print()
    print("=" * 60)
    print(f"CRN index {crn_index}")
    print("=" * 60)
    print(f"Reactants ({n_reactants}): {reactants}")
    print(f"Yield array shape: {yield_arr.shape}  "
          f"({n_grid} grid points x {len(species)} species)")

    # -------------------------------------------------------------------------
    # Rate constants
    # -------------------------------------------------------------------------
    print()
    print("Rate constants:")
    print(f"  {'Reaction':<20}  {'kf':>12}  {'kb':>12}  {'reversible'}")
    print(f"  {'-'*20}  {'-'*12}  {'-'*12}  {'-'*10}")
    for j, r in enumerate(reactions):
        rev = "yes" if (kf[j] > 0 and kb[j] > 0) else "no"
        print(f"  {r:<20}  {kf[j]:>12.6g}  {kb[j]:>12.6g}  {rev}")

    # -------------------------------------------------------------------------
    # Per-species yield statistics
    # -------------------------------------------------------------------------
    stats_df = yield_statistics(yield_arr, species)

    print()
    print("=" * 60)
    print("PER-SPECIES YIELD STATISTICS")
    print("(only grid points where the species is producible, yield > 0)")
    print("=" * 60)
    print()
    print("Central tendency:")
    print(stats_df[['n_valid_points','mean_yield','std_yield',
                    'min_yield','median_yield','max_yield']]
          .to_string(float_format=lambda x: f"{x:.5f}"))
    print()
    print("Percentiles and high-yield fraction:")
    print(stats_df[['p25_yield','median_yield','p75_yield','frac_yield_gt_half']]
          .to_string(float_format=lambda x: f"{x:.5f}"))

    # -------------------------------------------------------------------------
    # Switchability analysis
    # -------------------------------------------------------------------------
    dominant, valid_mask = dominant_product_map(yield_arr, species)
    sw = switchability_analysis(
        dominant, valid_mask, species, reactants, conc_grid)

    print()
    print("=" * 60)
    print("SWITCHABILITY ANALYSIS")
    print("=" * 60)
    print(f"Valid grid points (at least one producible species): "
          f"{sw['n_valid_points']} / {n_grid}")

    if sw['n_valid_points'] == 0:
        print("No grid point has any producible species — cannot assess switchability.")
    elif not sw['switchable']:
        print(f"NOT SWITCHABLE")
        print(f"  Dominant product is always: "
              f"{sw['dominant_species'][0]}  "
              f"(at all {sw['n_valid_points']} valid grid points)")
    else:
        print(f"SWITCHABLE")
        print(f"  Number of distinct dominant products: "
              f"{sw['n_dominant_species']}")
        print(f"  Dominant species: {sw['dominant_species']}")
        print()
        print("  Grid point counts per dominant species:")
        for sp_name, count in sorted(sw['dominant_counts'].items(),
                                     key=lambda x: -x[1]):
            frac = count / sw['n_valid_points']
            print(f"    {sp_name:<15}  {count:>5} grid points  "
                  f"({100*frac:.1f}%)")

        print()
        print("  Per-grid-point dominant product:")
        print(f"  {'Initial concentrations':<40}  {'Dominant'}")
        print(f"  {'-'*40}  {'-'*15}")
        for init_str, dom_name in sw['switching_detail']:
            print(f"  {init_str:<40}  {dom_name}")

    # -------------------------------------------------------------------------
    # Quick access reference
    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("QUICK ACCESS REFERENCE")
    print("=" * 60)
    print("""
# Load
meta      = pd.read_parquet(meta_file).iloc[0]
species   = list(meta['species'])
conc_grid = bytes_to_array(meta['conc_grid'])

ylds_df   = pd.read_parquet(ylds_file)
row       = ylds_df.iloc[crn_index]
reactants = list(row['reactants'])
yields    = bytes_to_array(row['yields'])
# shape: (num_c,)*n_reactants + (n_species,)
# yields[i, j, k, s] = yield of species[s] when
#   reactants[0] started at conc_grid[i]
#   reactants[1] started at conc_grid[j]
#   reactants[2] started at conc_grid[k]
# NaN = species not producible from that initial state,
#       or integration failed

# Get yield of a specific species at a specific grid point
s_idx = species.index('s3')
print(yields[2, 0, 4, s_idx])   # 3-reactant example

# Find dominant product at a grid point
y_at_point = yields[2, 0, 4, :]          # all species yields
y_valid = np.where(np.isfinite(y_at_point) & (y_at_point > 0),
                   y_at_point, -np.inf)
dominant_idx = np.argmax(y_valid)
print(species[dominant_idx])
""")


if __name__ == '__main__':
    main()
