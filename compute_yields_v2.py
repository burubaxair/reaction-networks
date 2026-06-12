"""
Compute structural yields for all CRN records in a crns parquet file.

Yield definition
----------------
For a given initial concentration vector n0 and species P:

    yield_P = (final_P - n0_P) / max_delta_P

where max_delta_P is the maximum theoretically achievable increase in P
consistent with stoichiometry and non-negativity (solved via LP).

Key optimisation
----------------
max_delta_P depends only on (n0, species_index), NOT on kinetic constants.
All CRNs sharing the same reactant combination have the same n0 grid, so
max_delta_P is precomputed ONCE per (reactant_combination, grid_point,
species) and reused across all CRNs in the group.  This reduces LP calls
from  n_crns × num_c^n_reactants × n_species
to    n_unique_reactant_combos × num_c^n_reactants × n_species.

Output parquet
--------------
One row per CRN, columns:
    reactants : list[str]   (copied from crns file)
    kf        : bytes       (copied from crns file)
    kb        : bytes       (copied from crns file)
    yields    : bytes       np.savez_compressed of N-D float64 array
                            shape = (num_c,)*n_reactants + (n_species,)
                            NaN where yield is undefined:
                              - max_delta_P <= 0  (species not producible)
                              - LP unbounded or failed
                              - integration failed at this grid point

Usage
-----
    python compute_yields.py <gml_file> <meta_file> <crns_file> <yields_file>
"""

import io
import os
import sys
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import linprog


# =============================================================================
# Array serialisation helpers
# =============================================================================

def bytes_to_array(b):
    return np.load(io.BytesIO(b))['arr']


def array_to_bytes(arr):
    buf = io.BytesIO()
    np.savez_compressed(buf, arr=arr)
    return buf.getvalue()


# =============================================================================
# Precompute max_delta array for one reactant combination
# =============================================================================

def precompute_max_delta_array(N, species, reactants, conc_grid):
    """
    Compute max_delta_P for every (grid_point, species) combination
    for a fixed reactant set.

    Called ONCE per unique reactant combination (not once per CRN).

    Speed strategy
    --------------
    The LP constraint matrix  A_ub = -N  is identical for every
    (grid_point, species) combination — only the right-hand side b_ub = n0
    and the objective c = -N[s_idx, :] change.

    We exploit this in two ways:
      1. Vectorised n0 construction: build all grid-point n0 vectors at
         once as a 2-D array (n_grid, n_species) using broadcasting, then
         iterate over rows rather than building each n0 inside the loop.
      2. Inner species loop is kept but A_ub is pre-negated once outside
         all loops so it is not recomputed 'n_grid × n_species' times.
         Each linprog call sees the same A_ub object (no copy), allowing
         the HiGHS presolve to work on a consistent matrix.

    For networks where n_species LPs share the same feasible region (same
    A_ub and b_ub), HiGHS internally reuses factorisation data within a
    single Python process.  Keeping the inner loop order as
    (grid_point outer, species inner) maximises cache reuse of b_ub.

    Parameters
    ----------
    N          : np.ndarray (n_species, n_reactions)
    species    : list of str, ordered
    reactants  : list of str, the designated reactant species
    conc_grid  : 1-D np.ndarray

    Returns
    -------
    max_delta_arr : np.ndarray, shape (num_c,)*n_reactants + (n_species,)
        NaN where LP failed, inf where unbounded.
    """
    n_species   = len(species)
    n_reactions = N.shape[1]
    n_reactants = len(reactants)
    num_c       = len(conc_grid)

    shape         = (num_c,) * n_reactants + (n_species,)
    max_delta_arr = np.full(shape, np.nan, dtype=np.float64)

    reactant_indices = [species.index(r) for r in reactants]

    # Pre-negate N once — used as A_ub = -N for every LP call
    A_ub = -N   # shape (n_species, n_reactions)

    # Pre-build all n0 vectors as a 2-D array:
    #   n0_all[flat_grid_index, species_index]
    # This avoids rebuilding n0 inside the loop.
    all_grid_indices = list(
        itertools.product(range(num_c), repeat=n_reactants))
    n_grid = len(all_grid_indices)   # = num_c^n_reactants

    n0_all = np.zeros((n_grid, n_species), dtype=np.float64)
    for flat_idx, grid_indices in enumerate(all_grid_indices):
        for k, s_idx in enumerate(reactant_indices):
            n0_all[flat_idx, s_idx] = conc_grid[grid_indices[k]]

    # Pre-build objective vectors for all species: shape (n_species, n_reactions)
    # c[s_idx] = -N[s_idx, :]  (negated for minimisation)
    C = -N   # C[s_idx, :] is the objective for species s_idx
             # (same array as A_ub transposed — computed once)

    # LP bounds: ξ free for reversible reactions
    bounds = [(None, None)] * n_reactions

    # Main loop: outer = grid points, inner = species
    # This order keeps b_ub = n0 fixed while cycling through objectives,
    # which is the fastest pattern for the HiGHS solver reuse.
    for flat_idx, grid_indices in enumerate(all_grid_indices):
        b_ub = n0_all[flat_idx]   # view, no copy

        for s_idx in range(n_species):
            res = linprog(C[s_idx], A_ub=A_ub, b_ub=b_ub,
                          bounds=bounds, method='highs')
            if res.status == 3:        # unbounded
                val = np.inf
            elif res.success:
                val = float(-res.fun)
            else:
                val = np.nan
            max_delta_arr[grid_indices + (s_idx,)] = val

    return max_delta_arr


# =============================================================================
# Vectorised yield computation given precomputed max_delta_arr
# =============================================================================

def yields_from_max_delta(final_conc, init_conc_arr, max_delta_arr):
    """
    Compute the yield array using numpy operations only — no Python loops.

    Parameters
    ----------
    final_conc    : np.ndarray, shape (num_c,...,n_species)
    init_conc_arr : np.ndarray, same shape — initial concentrations
    max_delta_arr : np.ndarray, same shape — precomputed max deltas

    Returns
    -------
    yield_arr : np.ndarray, same shape
        NaN wherever:
          - max_delta_arr <= 0   (species not producible from this n0)
          - max_delta_arr is inf or nan
          - final_conc is NaN    (integration failed)
    """
    delta_observed = final_conc - init_conc_arr   # NaN propagates from final_conc

    # Mask out positions where yield is undefined:
    #   max_delta <= 0  : species cannot be produced
    #   max_delta is inf: LP was unbounded (no stoichiometric constraint)
    #   max_delta is nan: LP failed
    valid = (max_delta_arr > 0) & np.isfinite(max_delta_arr)

    # Suppress divide-by-zero warning for the invalid positions —
    # we overwrite them with NaN immediately after
    with np.errstate(invalid='ignore', divide='ignore'):
        yield_arr = np.where(valid, delta_observed / max_delta_arr, np.nan)

    return yield_arr


# =============================================================================
# Build init_conc_arr for one CRN (same logic as in stats scripts)
# =============================================================================

def build_init_conc_arr(reactants, species, conc_grid, shape):
    """
    Build initial concentration array of the given shape.
    Reactant species vary along their respective axes; others are 0.
    """
    n_reactants = len(reactants)
    num_c       = len(conc_grid)
    init_conc_arr = np.zeros(shape, dtype=np.float64)
    grid_shape    = shape[:-1]   # all axes except the species axis

    for k, sp in enumerate(reactants):
        s_idx   = species.index(sp)
        reshape = [1] * n_reactants
        reshape[k] = num_c
        grid_vals = conc_grid.reshape(reshape)
        init_conc_arr[..., s_idx] = np.broadcast_to(grid_vals, grid_shape)

    return init_conc_arr


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Compute structural yields for all CRN records.',
        usage='compute_yields.py [-h] gml_file meta_file crns_file yields_file'
    )
    parser.add_argument('gml_file',    type=str,
                        help='Path to the .gml network file.')
    parser.add_argument('meta_file',   type=str,
                        help='Path to the *_meta.parquet file.')
    parser.add_argument('crns_file',   type=str,
                        help='Path to the *_crns.parquet file.')
    parser.add_argument('yields_file', type=str,
                        help='Output path for the yields .parquet file.')
    args = parser.parse_args()

    # Validate inputs
    for path, label in [(args.gml_file,    'GML file'),
                        (args.meta_file,   'Meta file'),
                        (args.crns_file,   'CRNs file')]:
        if not os.path.isfile(path):
            print(f"ERROR: {label} not found: {path}", file=sys.stderr)
            sys.exit(1)

    # -------------------------------------------------------------------------
    # Load metadata
    # -------------------------------------------------------------------------
    meta      = pd.read_parquet(args.meta_file).iloc[0]
    species   = list(meta['species'])
    reactions = list(meta['reactions'])
    conc_grid = bytes_to_array(meta['conc_grid'])
    n_species   = len(species)
    n_reactions = len(reactions)

    # print(f"Species    ({n_species}): {species}", flush=True)
    # print(f"Reactions  ({n_reactions}): {reactions}", flush=True)
    # print(f"Conc grid  ({len(conc_grid)} points): {conc_grid}", flush=True)

    # -------------------------------------------------------------------------
    # Build stoichiometric matrix from the GML file.
    # The GML file is passed explicitly as the first argument.
    # -------------------------------------------------------------------------
    import networkx as nx
    from analysis import stoichiometries

    G           = nx.read_gml(args.gml_file)
    stoich_dict = stoichiometries(G)

    # Build N aligned with the species and reactions ordering from metadata
    species_index  = {s: i for i, s in enumerate(species)}
    reaction_index = {r: j for j, r in enumerate(reactions)}
    N = np.zeros((n_species, n_reactions), dtype=np.float64)
    for r, stoich in stoich_dict.items():
        j = reaction_index[r]
        for sp, coeff in stoich.items():
            N[species_index[sp], j] = coeff

    # print(f"Stoichiometric matrix N: {N.shape}", flush=True)

    # -------------------------------------------------------------------------
    # Load CRN records
    # -------------------------------------------------------------------------
    # print(f"Loading {args.crns_file} ...", flush=True)
    crns_df = pd.read_parquet(args.crns_file)
    n_crns  = len(crns_df)
    # print(f"Total CRN records: {n_crns}", flush=True)
    if n_crns == 0:
        sys.exit(0)

    # -------------------------------------------------------------------------
    # Group CRNs by reactant combination.
    # Within each group, all CRNs share the same n0 grid, so max_delta_arr
    # is computed once and reused for every CRN in the group.
    # -------------------------------------------------------------------------
    crns_df['reactants_key'] = crns_df['reactants'].apply(
        lambda r: ','.join(list(r))
    )
    groups = crns_df.groupby('reactants_key', sort=False)
    n_unique = len(groups)
    # print(f"Unique reactant combinations: {n_unique}", flush=True)
    # print(f"LP calls required: "
    #       f"{n_unique} × {len(conc_grid)}^n_reactants × {n_species} "
    #       f"(instead of {n_crns} × ... without grouping)", flush=True)

    # -------------------------------------------------------------------------
    # Process each group
    # -------------------------------------------------------------------------
    # Pre-allocate output record list in original CRN order
    yield_records = [None] * n_crns
    crns_df = crns_df.reset_index(drop=True)   # ensure integer index

    for group_num, (reactants_key, group) in enumerate(groups):

        reactants = list(group.iloc[0]['reactants'])

        # print(f"  Group {group_num + 1}/{n_unique}: "
        #       f"reactants=({reactants_key}), "
        #       f"{len(group)} CRNs ...", flush=True)

        # ------------------------------------------------------------------
        # Precompute max_delta_arr for this reactant combination.
        # This is the only place LP is called.
        # Cost: num_c^n_reactants × n_species LP calls.
        # ------------------------------------------------------------------
        max_delta_arr = precompute_max_delta_array(
            N, species, reactants, conc_grid)

        # ------------------------------------------------------------------
        # Build init_conc_arr (same for all CRNs in this group)
        # ------------------------------------------------------------------
        # Use the shape of the first CRN's final_conc to get the right shape
        first_final = bytes_to_array(group.iloc[0]['final_conc'])
        init_conc_arr = build_init_conc_arr(
            reactants, species, conc_grid, first_final.shape)

        # ------------------------------------------------------------------
        # Apply vectorised yield computation to every CRN in the group.
        # No LP calls here — pure numpy array operations.
        # ------------------------------------------------------------------
        for row_pos, (df_idx, row) in enumerate(group.iterrows()):
            final_conc = bytes_to_array(row['final_conc'])

            yield_arr = yields_from_max_delta(
                final_conc, init_conc_arr, max_delta_arr)

            yield_records[df_idx] = {
                'reactants': row['reactants'],
                'kf'       : row['kf'],
                'kb'       : row['kb'],
                'yields'   : array_to_bytes(yield_arr),
            }

    # -------------------------------------------------------------------------
    # Write output parquet
    # -------------------------------------------------------------------------
    yields_df = pd.DataFrame(yield_records)
    yields_df.to_parquet(args.yields_file, engine='pyarrow',
                         compression='zstd', index=False)

    example_shape = bytes_to_array(yield_records[0]['yields']).shape
    # print(f"\nDone. Yields written to {args.yields_file}", flush=True)
    # print(f"Yield array shape per CRN: {example_shape}", flush=True)


if __name__ == '__main__':
    main()
