"""
Re-integrate kinetic equations for sampled CRNs on a refined concentration
grid and store final concentrations and yields.

For each row in the input sample CSV (produced by sample_crns.py) this script:
  1. Reads the GML file to reconstruct the network and stoichiometric matrix.
  2. Builds a refined concentration grid over [c_min, c_max] with user-defined
     number of points.
  3. Integrates the ODE at every grid point.
  4. Computes structural yields via LP (same method as compute_yields.py).
  5. Saves three NPZ files per CRN into the output directory:
       {filebase}__{crn_index}_meta.npz
       {filebase}__{crn_index}_conc.npz
       {filebase}__{crn_index}_yields.npz

Array shapes
------------
final_conc and yields both have shape  (num_c,)*n_reactants + (n_species,)
where num_c is the number of refined grid points per axis.
Axis k corresponds to reactants[k] sweeping the refined grid.
Last axis indexes species in the order stored in _meta.npz['species'].
NaN in final_conc: ODE integration failed at that grid point.
NaN in yields: species not producible from that initial state (LP gives
               max_delta <= 0) or integration failed.

Usage
-----
    python refine_crns.py <sample_csv> <output_dir>
                          [--num_c 21]
                          [--c_min 0.1] [--c_max 0.9]
                          [--row_start 0] [--row_end -1]

Arguments
---------
    sample_csv   : CSV produced by sample_crns.py
    output_dir   : directory where NPZ files are written
    --num_c      : number of grid points per reactant axis (default 21)
    --c_min      : minimum initial concentration (default 0.1)
    --c_max      : maximum initial concentration (default 0.9)
    --row_start  : first row index to process (0-based, default 0)
                   Used for HPC job arrays: each job processes a slice.
    --row_end    : last row index exclusive (-1 means process to end)
                   Used for HPC job arrays.

HPC / parallelisation
---------------------
This script processes rows sequentially but exposes --row_start / --row_end
so that a SLURM job array can split the work across many nodes.

Example SLURM array script (slurm_refine.sh):
----------------------------------------------
    #!/bin/bash
    #SBATCH --array=0-999         # 1000 jobs
    #SBATCH --ntasks=1
    #SBATCH --cpus-per-task=1
    #SBATCH --mem=4G
    #SBATCH --time=01:00:00

    python refine_crns.py sample3.csv output_dir/ \\
        --num_c 21 \\
        --row_start $SLURM_ARRAY_TASK_ID \\
        --row_end   $((SLURM_ARRAY_TASK_ID + 1))

This runs one CRN per job.  For batches of N CRNs per job:
    --row_start $((SLURM_ARRAY_TASK_ID * N))
    --row_end   $((SLURM_ARRAY_TASK_ID * N + N))

If you want to parallelise within a node (multiprocessing), use the
--nproc argument which parallelises across grid points within one CRN.
"""

import io
import os
import sys
import argparse
import itertools

import numpy as np
import pandas as pd
import networkx as nx

from scipy.optimize import linprog

# Local imports — same as the main pipeline
from integrator import graph2ode, solve_ode_system
from analysis   import stoichiometries


# =============================================================================
# ODE integration parameters (same as main pipeline)
# =============================================================================
FIRST_STEP = 1e-6
MAX_STEP   = 0.1
RTOL       = 1e-3
ATOL       = 1e-6
EPS        = 1e-8   # floor for LP denominators


# =============================================================================
# Stoichiometric matrix construction
# =============================================================================

def build_stoich_matrix(stoich_dict, species, reactions):
    """
    Build N (n_species x n_reactions) from stoich_dict.
    Row order matches `species`, column order matches `reactions`.
    Negative = reactant side, positive = product side.
    """
    n_sp = len(species)
    n_rx = len(reactions)
    sp_idx = {s: i for i, s in enumerate(species)}
    rx_idx = {r: j for j, r in enumerate(reactions)}
    N = np.zeros((n_sp, n_rx), dtype=np.float64)
    for r, stoich in stoich_dict.items():
        j = rx_idx[r]
        for sp, coeff in stoich.items():
            N[sp_idx[sp], j] = coeff
    return N


# =============================================================================
# LP: precompute max_delta for all (grid_point, species) combinations
# =============================================================================

def precompute_max_delta(N, species, reactants, conc_grid):
    """
    Compute max_delta_P for every (grid_point, species) combination.

    max_delta_P = maximum achievable increase in species P from initial
    state n0, subject to no species going negative (stoichiometric constraint).

    This is solved as:
        maximise  N[idx_P, :] . xi
        subject to  n0 + N . xi >= 0
        xi unbounded (reversible reactions)

    The LP depends only on (n0, species_index) — not on kinetics — so it
    is computed once per CRN and reused for all grid points.

    Returns
    -------
    max_delta_arr : np.ndarray, shape (num_c,)*n_reactants + (n_species,)
        max_delta_arr[i,j,...,s] = max achievable delta for species[s]
        when reactants start at the grid values indexed by (i,j,...).
        np.inf : LP unbounded (unconstrained product)
        np.nan : LP failed
    """
    n_species   = len(species)
    n_reactions = N.shape[1]
    n_reactants = len(reactants)
    num_c       = len(conc_grid)

    reactant_indices = [species.index(r) for r in reactants]
    A_ub   = -N
    bounds = [(None, None)] * n_reactions
    # Pre-build all objective vectors: C[s_idx, :] = -N[s_idx, :]
    C      = -N

    shape         = (num_c,) * n_reactants + (n_species,)
    max_delta_arr = np.full(shape, np.nan, dtype=np.float64)

    all_grid_indices = list(itertools.product(range(num_c), repeat=n_reactants))

    # Pre-build all n0 vectors: shape (n_grid, n_species)
    n_grid = len(all_grid_indices)
    n0_all = np.zeros((n_grid, n_species), dtype=np.float64)
    for flat_idx, grid_indices in enumerate(all_grid_indices):
        for k, s_idx in enumerate(reactant_indices):
            n0_all[flat_idx, s_idx] = conc_grid[grid_indices[k]]

    # Solve n_grid * n_species LPs.  Loop order: grid outer, species inner
    # keeps b_ub fixed while cycling objectives — best for solver cache reuse.
    for flat_idx, grid_indices in enumerate(all_grid_indices):
        b_ub = n0_all[flat_idx]
        for s_idx in range(n_species):
            res = linprog(C[s_idx], A_ub=A_ub, b_ub=b_ub,
                          bounds=bounds, method='highs')
            if res.status == 3:
                val = np.inf
            elif res.success:
                val = float(-res.fun)
            else:
                val = np.nan
            max_delta_arr[grid_indices + (s_idx,)] = val

    return max_delta_arr


# =============================================================================
# Main processing function for one CRN row
# =============================================================================

def process_crn_row(row, output_dir, conc_grid):
    """
    Integrate ODE and compute yields for one CRN.
    Writes three NPZ files to output_dir.
    Returns True on success, False on failure.
    """
    filebase   = row['filebase']
    crn_index  = int(row['crn_index'])
    gml_file   = row['gml_file']
    meta_file  = row['meta_file']
    reactants  = row['reactants'].split('|')
    kf_vals    = np.array([float(v) for v in row['kf'].split('|')])
    kb_vals    = np.array([float(v) for v in row['kb'].split('|')])
    sw_degree  = float(row['switchability_degree'])

    tag = f"{filebase}__{crn_index}"

    # Skip if all three output files already exist (resume support)
    meta_out  = os.path.join(output_dir, f"{tag}_meta.npz")
    conc_out  = os.path.join(output_dir, f"{tag}_conc.npz")
    yield_out = os.path.join(output_dir, f"{tag}_yields.npz")
    if all(os.path.exists(p) for p in [meta_out, conc_out, yield_out]):
        print(f"  SKIP {tag}: already done", flush=True)
        return True

    # ------------------------------------------------------------------
    # Load network
    # ------------------------------------------------------------------
    try:
        G = nx.read_gml(gml_file)
    except Exception as e:
        print(f"  ERROR reading GML {gml_file}: {e}", file=sys.stderr)
        return False

    species   = [n for n, d in G.nodes(data=True)
                 if d.get('bipartite') == 'species']
    reactions = [n for n, d in G.nodes(data=True)
                 if d.get('bipartite') == 'reactions']

    # Validate that kf/kb length matches reactions
    if len(kf_vals) != len(reactions) or len(kb_vals) != len(reactions):
        print(f"  ERROR {tag}: kf/kb length {len(kf_vals)} != "
              f"n_reactions {len(reactions)}", file=sys.stderr)
        return False

    stoich_dict = stoichiometries(G)
    order_dict  = {r: {s: abs(c) for s, c in stoich_dict[r].items()}
                   for r in stoich_dict}

    # Build k_dict in the format expected by graph2ode
    k_dict = {r: (float(kf_vals[j]), float(kb_vals[j]))
               for j, r in enumerate(reactions)}

    n_species   = len(species)
    n_reactants = len(reactants)
    num_c       = len(conc_grid)

    # ------------------------------------------------------------------
    # Build stoichiometric matrix and precompute max_delta for LP yields
    # ------------------------------------------------------------------
    N             = build_stoich_matrix(stoich_dict, species, reactions)
    max_delta_arr = precompute_max_delta(N, species, reactants, conc_grid)

    # ------------------------------------------------------------------
    # Allocate output arrays
    # ------------------------------------------------------------------
    grid_shape   = (num_c,) * n_reactants
    result_shape = grid_shape + (n_species,)
    final_conc_arr = np.full(result_shape, np.nan, dtype=np.float64)
    yields_arr     = np.full(result_shape, np.nan, dtype=np.float64)

    reactant_indices = [species.index(r) for r in reactants]
    init_conc_base   = {s: 0.0 for s in species}

    # ------------------------------------------------------------------
    # Integrate ODE at every grid point
    # ------------------------------------------------------------------
    ode_func, ode_species = graph2ode(G, k_dict, order_dict)

    for grid_indices in itertools.product(range(num_c), repeat=n_reactants):
        # Set initial concentrations for this grid point
        init_conc = dict(init_conc_base)
        for k, s_idx in enumerate(reactant_indices):
            init_conc[species[s_idx]] = conc_grid[grid_indices[k]]

        # Skip if all fluxes are zero (no reaction can proceed)
        # Quick check: if all reactant concentrations lead to zero forward flux
        # for every reaction we skip. We check if any reactant-side species
        # in any reaction has nonzero concentration.
        has_flux = any(
            init_conc.get(sp, 0.0) > 0
            for r in reactions
            for sp, coeff in stoich_dict[r].items()
            if coeff < 0 and k_dict[r][0] > 0
        ) or any(
            init_conc.get(sp, 0.0) > 0
            for r in reactions
            for sp, coeff in stoich_dict[r].items()
            if coeff > 0 and k_dict[r][1] > 0
        )
        if not has_flux:
            continue

        try:
            sol = solve_ode_system(
                ode_func, ode_species, init_conc,
                FIRST_STEP, MAX_STEP, RTOL, ATOL,
                t_span=(0, 1),
                use_steady_state_event=False
            )
            final = sol.y[:, -1].copy()
            final[np.abs(final) < 1e-8] = 0.0

            # Store final concentrations, reordering from ode_species order
            # to the canonical `species` order
            for s_idx, sp in enumerate(species):
                final_conc_arr[grid_indices + (s_idx,)] = \
                    final[ode_species.index(sp)]

        except Exception:
            # Integration failure — NaN stays in the array
            continue

    # ------------------------------------------------------------------
    # Compute yields from final concentrations and max_delta
    # ------------------------------------------------------------------
    # Build initial concentration array for delta computation
    init_arr = np.zeros(result_shape, dtype=np.float64)
    for k, s_idx in enumerate(reactant_indices):
        reshape    = [1] * n_reactants
        reshape[k] = num_c
        grid_vals  = conc_grid.reshape(reshape)
        init_arr[..., s_idx] = np.broadcast_to(grid_vals, grid_shape)

    # delta = final - init; NaN propagates from failed integrations
    delta = final_conc_arr - init_arr

    # yields[g, s] = delta[g, s] / max_delta[g, s]
    # Only defined when max_delta > 0 and finite
    valid_max = (max_delta_arr > 0) & np.isfinite(max_delta_arr)
    with np.errstate(invalid='ignore', divide='ignore'):
        yields_arr = np.where(valid_max, delta / max_delta_arr, np.nan)

    # ------------------------------------------------------------------
    # Write output files
    # ------------------------------------------------------------------
    # Meta: everything needed to interpret the arrays
    np.savez_compressed(meta_out,
        species      = np.array(species,   dtype=object),
        reactions    = np.array(reactions,  dtype=object),
        reactants    = np.array(reactants,  dtype=object),
        conc_grid    = conc_grid,
        kf           = kf_vals,
        kb           = kb_vals,
        filebase     = np.array(filebase),
        crn_index    = np.array(crn_index),
        switchability_degree = np.array(sw_degree),
    )

    # Final concentrations
    np.savez_compressed(conc_out,
        final_conc = final_conc_arr,
    )

    # Yields
    np.savez_compressed(yield_out,
        yields = yields_arr,
    )

    print(f"  Done {tag}: grid {grid_shape}, "
          f"{np.sum(np.isfinite(final_conc_arr[...,0]))} valid points",
          flush=True)
    return True


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Re-integrate sampled CRNs on a refined concentration grid.'
    )
    parser.add_argument('sample_csv',  type=str,
                        help='CSV from sample_crns.py.')
    parser.add_argument('output_dir',  type=str,
                        help='Directory for output NPZ files.')
    parser.add_argument('--num_c',     type=int,   default=21,
                        help='Grid points per reactant axis (default 21).')
    parser.add_argument('--c_min',     type=float, default=0.1,
                        help='Minimum initial concentration (default 0.1).')
    parser.add_argument('--c_max',     type=float, default=0.9,
                        help='Maximum initial concentration (default 0.9).')
    parser.add_argument('--row_start', type=int,   default=0,
                        help='First row to process, 0-based (default 0). '
                             'Use with --row_end for HPC job arrays.')
    parser.add_argument('--row_end',   type=int,   default=-1,
                        help='Last row exclusive (-1 = process to end). '
                             'Use with --row_start for HPC job arrays.')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    conc_grid = np.linspace(args.c_min, args.c_max, num=args.num_c)
    print(f"Refined grid: {args.num_c} points from "
          f"{args.c_min} to {args.c_max}", flush=True)
    print(f"Grid values: {conc_grid}", flush=True)

    sample_df = pd.read_csv(args.sample_csv)
    total_rows = len(sample_df)

    # Slice rows for this job
    row_start = args.row_start
    row_end   = total_rows if args.row_end == -1 else args.row_end
    row_end   = min(row_end, total_rows)
    subset    = sample_df.iloc[row_start:row_end].reset_index(drop=True)

    print(f"Processing rows {row_start}:{row_end} "
          f"({len(subset)} CRNs) out of {total_rows} total.", flush=True)

    n_ok  = 0
    n_err = 0
    for _, row in subset.iterrows():
        ok = process_crn_row(row, args.output_dir, conc_grid)
        if ok:
            n_ok += 1
        else:
            n_err += 1

    print(f"\nDone: {n_ok} succeeded, {n_err} failed.", flush=True)


if __name__ == '__main__':
    main()
