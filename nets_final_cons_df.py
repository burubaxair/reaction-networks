"""
Calculates the final concentration of every species after ODE integration,
organised as one record per chemical reaction network (CRN).

Data model
----------
One GML file defines a fixed network topology and stoichiometry.
A CRN is fully specified by:
  - that topology / stoichiometry  (from the GML file)
  - a choice of reactant species   (which species get non-zero initial concs)
  - a set of kinetic rate constants (kf, kb per reaction)

For each CRN the result is a multidimensional array of final concentrations.

Shape of final_conc for n_reactants reactants and n_species species,
with num_c = 5 grid points per axis:

  1 reactant  (e.g. A):           shape (5, n_species)
    final_conc[i, s] = final conc of species[s] when A started at conc_grid[i]

  2 reactants (e.g. A, B):        shape (5, 5, n_species)
    final_conc[i, j, s] = final conc of species[s]
                          when A started at conc_grid[i], B at conc_grid[j]

  3 reactants (e.g. A, B, C):     shape (5, 5, 5, n_species)
    final_conc[i, j, k, s] = final conc of species[s]
                              when A at conc_grid[i], B at conc_grid[j],
                              C at conc_grid[k]

Axis order in final_conc always matches the order of the reactants list.
The last axis always indexes species in the order stored in the meta file.
Failed integrations and zero-flux grid points are stored as NaN so the
array is always complete and regularly shaped.

Output: two Parquet files
--------------------------
meta_file  —  one row, written once per GML file
    species    : list[str]   ordered species names
    reactions  : list[str]   ordered reaction names
    conc_grid  : bytes       np.savez_compressed of the 1-D concentration grid

crns_file  —  one row per CRN
    reactants  : list[str]   ordered reactant species names (= axis order)
    kf         : bytes       np.savez_compressed of 1-D forward-rate array
    kb         : bytes       np.savez_compressed of 1-D reverse-rate array
    final_conc : bytes       np.savez_compressed of the N-D result array

Reading back
------------
    import io, numpy as np, pandas as pd

    meta = pd.read_parquet('net_meta.parquet').iloc[0]
    species   = meta['species']
    reactions = meta['reactions']
    conc_grid = np.load(io.BytesIO(meta['conc_grid']))['arr']

    crns = pd.read_parquet('net_crns.parquet')
    for _, row in crns.iterrows():
        reactants  = row['reactants']
        kf         = np.load(io.BytesIO(row['kf']))['arr']
        kb         = np.load(io.BytesIO(row['kb']))['arr']
        final_conc = np.load(io.BytesIO(row['final_conc']))['arr']
        # e.g. for 2 reactants:
        # final_conc[i, j, s] = final conc of species[s] when
        #   reactants[0] started at conc_grid[i],
        #   reactants[1] started at conc_grid[j]

Usage
-----
    python nets_final_cons.py <gml_file> <meta_file> <crns_file>
                              [--n_reactants N] [--nproc P]

Arguments
---------
    gml_file      : path to a single .gml network file
    meta_file     : path for the output metadata .parquet file
    crns_file     : path for the output CRN records .parquet file
    --n_reactants : number of reactant species per CRN (default 3)
    --nproc       : number of worker processes (default: all CPUs)

Windows / Linux compatibility
------------------------------
 - multiprocessing start method: 'spawn' on Windows, 'fork' on Linux/Mac
 - SIGINT (Ctrl+C) is caught in the main process only
 - All paths use os.path.join
"""

from integrator import graph2ode, solve_ode_system
from analysis import stoichiometries

import io
import numpy as np
import networkx as nx
import math
import signal
import sys
import os
import argparse

import pandas as pd

from itertools import combinations
from scipy.stats import loguniform
from scipy.linalg import null_space
from multiprocessing import Pool, cpu_count, set_start_method

np.set_printoptions(legacy='1.25')


# =============================================================================
# Global state — main process only
# =============================================================================
stop_processing = False 
current_pool    = None


def signal_handler(sig, frame):
    """SIGINT handler installed only in the main process."""
    global stop_processing, current_pool
    print("\nCtrl+C received — finishing current batch and exiting...", flush=True)
    stop_processing = True
    if current_pool is not None:
        current_pool.terminate()
        current_pool.join()
        current_pool = None


def _worker_init():
    """
    Run inside every worker immediately after spawn/fork.
    Prevents workers from acting on SIGINT themselves.
    """
    if sys.platform == 'win32':
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGINT, signal.SIG_DFL)


# =============================================================================
# Numerical / physical parameters
# =============================================================================
TOL        = 1e-12    # tolerance for null-space membership
rate_min   = 0.01     # minimum rate used to bound log-uniform sampling
rate_max   = 10.0     # maximum rate used to bound log-uniform sampling
c_min      = 0.1      # minimum initial concentration on the grid
c_max      = 0.9      # maximum initial concentration on the grid
num_c      = 5        # grid points per reactant axis
first_step = 1e-6     # initial step size for ODE integrator
max_step   = 0.1      # maximum step size for ODE integrator
rtol       = 1e-3     # relative tolerance for ODE solver
atol       = 1e-6     # absolute tolerance for ODE solver
p_zero     = 1.0/1000.0  # probability of making a non-cycle reaction irreversible

# 1-D concentration grid - shared across all CRNs from one GML file
conc_values = np.linspace(c_min, c_max, num=num_c)


# =============================================================================
# Array serialisation helpers
# =============================================================================

def array_to_bytes(arr):
    """
    Serialise a numpy array to compressed bytes using np.savez_compressed.
    Stored under key 'arr' for unambiguous retrieval.
    """
    buf = io.BytesIO()
    np.savez_compressed(buf, arr=arr)
    return buf.getvalue()


def bytes_to_array(b):
    """Deserialise bytes produced by array_to_bytes."""
    return np.load(io.BytesIO(b))['arr']


# =============================================================================
# Utility functions
# =============================================================================

def has_non_zero_tuple(rate_dict):
    """
    Return True if at least one reaction has a non-zero rate in either direction.
    This guards against integrating a system where nothing can happen (all fluxes
    are zero because all concentrations of reactants happen to be zero).
    """
    return any(
        isinstance(v, tuple) and any(item != 0 for item in v)
        for v in rate_dict.values()
    )


def build_stoichiometric_matrix(species, reactions, stoich_dict):
    """
    Rows : species   (in the order given by species)
    Cols : reactions (in the order given by reactions)

    Positive entries = products, negative entries = reactants, matching the
    sign convention used by stoichiometries() from the analysis module.
    """
    species_index = {s: i for i, s in enumerate(species)}
    S = np.zeros((len(species), len(reactions)))
    for j, rname in enumerate(reactions):
        for sp, coeff in stoich_dict[rname].items():
            S[species_index[sp], j] += coeff
    return S


def reactions_in_cycles(S, reactions):
    """
    Return dict {reaction_name: bool}.
    True if the reaction participates in at least one stoichiometric cycle.
    Cycle reactions must remain reversible to satisfy detailed balance.
    """
    N = null_space(S)
    in_cycle = np.zeros(len(reactions), dtype=bool)
    for j in range(N.shape[1]):
        in_cycle |= np.abs(N[:, j]) > TOL
    return dict(zip(reactions, in_cycle))


# =============================================================================
# Worker function — one call per CRN (one reactant_tuple + one k_dict)
# =============================================================================

def process_crn(args):
    """
    Integrate the ODE system for every point on the initial-concentration
    grid and return a single CRN record.

    Parameters (single tuple for Pool.imap_unordered)
    --------------------------------------------------
    reactant_tuple : tuple of str
        Species designated as reactants; defines axis order of final_conc.
    k_dict         : dict {reaction: (kf, kb)}
    G              : nx.Graph
    order_dict     : dict {reaction: {species: kinetic_order}}
    reactions      : list of str
    stoich_dict    : dict {reaction: {species: stoich_coeff}}
    species        : list of str

    Returns
    -------
    dict with keys:
        reactants  : list[str]
        kf         : bytes   compressed 1-D float64, length = n_reactions
        kb         : bytes   compressed 1-D float64, length = n_reactions
        final_conc : bytes   compressed N-D float64,
                             shape = (num_c,)*n_reactants + (n_species,),
                             NaN where integration failed or flux was zero
    None if every grid point failed.
    """
    import itertools # local import to avoid polluting module namespace in workers

    (reactant_tuple, k_dict, G, order_dict,
     reactions, stoich_dict, species) = args

    n_reactants = len(reactant_tuple)
    n_species   = len(species)

    # Allocate result array pre-filled with NaN.
    # Shape: (num_c,)*n_reactants + (n_species,)
    final_conc_arr = np.full(
        (num_c,) * n_reactants + (n_species,),
        np.nan,
        dtype=np.float64
    )

    # Concentration dict; non-reactant species stay 0.0 throughout
    init_conc = {s: 0.0 for s in species}

    any_success = False

    for grid_indices in itertools.product(range(num_c), repeat=n_reactants):

        # Set initial concentrations for this grid point
        for k, sp in enumerate(reactant_tuple):
            init_conc[sp] = conc_values[grid_indices[k]]

        # Check for non-zero flux before integrating
        rate_dict = {}
        for r in reactions:
            forward = k_dict[r][0] * math.prod(
                init_conc[s] ** abs(coeff)
                for s, coeff in stoich_dict[r].items() if coeff < 0
            )
            reverse = k_dict[r][1] * math.prod(
                init_conc[s] ** abs(coeff)
                for s, coeff in stoich_dict[r].items() if coeff > 0
            )
            rate_dict[r] = (forward, reverse)
        # print(k_dict)
        if not has_non_zero_tuple(rate_dict):
            # Zero flux — leave NaN in the array for this grid point
            # print("Zero flux")
            continue
        # Integrate the ODE 
        try:
            ode_func, ode_species = graph2ode(G, k_dict, order_dict)
            sol = solve_ode_system(
                ode_func, ode_species, init_conc,
                first_step, max_step, rtol, atol,
                t_span=(0, 1),
                use_steady_state_event=False
            )
            # print(f"Integration completed: success={sol.success}, status={sol.status}, message={sol.message}")
            final_c = sol.y[:, -1].copy()
            final_c[np.abs(final_c) < 1e-8] = 0.0

            # ode_species defines the integrator's ordering, which may differ
            # from our `species` list — reorder explicitly into the last axis.
            for s_idx, sp in enumerate(species):
                final_conc_arr[grid_indices + (s_idx,)] = final_c[ode_species.index(sp)]

            any_success = True

        except Exception:
            # Integration failure — NaN stays for this grid point
            # print("Integration failure")
            continue

    if not any_success:
        # print("No success")
        return None

    kf_arr = np.array([k_dict[r][0] for r in reactions], dtype=np.float64)
    kb_arr = np.array([k_dict[r][1] for r in reactions], dtype=np.float64)

    return {
        'reactants' : list(reactant_tuple),
        'kf'        : array_to_bytes(kf_arr),
        'kb'        : array_to_bytes(kb_arr),
        'final_conc': array_to_bytes(final_conc_arr),
    }


# =============================================================================
# Processing of single topology+stoichiometry
# =============================================================================

def process_single_gml(gml_path, meta_file, crns_file, nproc, n_reactants):
    """
    Run the full analysis for one GML network file.

    Parameters
    ----------
    gml_path    : str   Full path to the .gml file.
    meta_file   : str   Full path for the output metadata .parquet file.
    crns_file   : str   Full path for the output CRN records .parquet file.
    nproc       : int   Number of worker processes.
    n_reactants : int   Number of reactant species per CRN.

    Returns
    -------
    int  Total number of CRN records written.
    """
    global stop_processing, current_pool

    if not os.path.exists(gml_path):
        print(f"ERROR: File not found: {gml_path}", flush=True)
        return 0

    G = nx.read_gml(gml_path)

    species   = [n for n, d in G.nodes(data=True) if d.get("bipartite") == 'species']
    reactions = [n for n, d in G.nodes(data=True) if d.get("bipartite") == 'reactions']

    # Minimum-species guard
    min_species = n_reactants + 1
    if len(species) < min_species:
        print(
            f"SKIP: only {len(species)} species "
            f"(need >= {min_species} for {n_reactants} reactants)",
            flush=True
        )
        return 0

    # ------------------------------------------------------------------
    # Write metadata file
    # ------------------------------------------------------------------
    meta_df = pd.DataFrame([{
        'species'  : species,
        'reactions': reactions,
        'conc_grid': array_to_bytes(conc_values),
    }])
    meta_df.to_parquet(meta_file, engine='pyarrow', compression='zstd', index=False)

    # ------------------------------------------------------------------
    # Stoichiometry, kinetic orders, stoichiometric matrix
    # ------------------------------------------------------------------
    stoich_dict = stoichiometries(G)
    order_dict  = {
        r: {s: abs(coeff) for s, coeff in stoich_dict[r].items()}
        for r in stoich_dict
    }
    S = build_stoichiometric_matrix(species, reactions, stoich_dict)
    # print(S)
    # ------------------------------------------------------------------
    # Rate-constant sampling bounds
    # k_min = rate_min / c_max^n  (highest conc -> smallest k)
    # k_max = rate_max / c_min^n  (lowest  conc -> largest  k)
    # ------------------------------------------------------------------
    k_min = {}
    k_max = {}
    for r in reactions:
        k_min[r] = (
            rate_min / math.prod(c_max ** abs(coeff)
                                 for s, coeff in stoich_dict[r].items() if coeff < 0) or rate_min,
            rate_min / math.prod(c_max ** abs(coeff)
                                 for s, coeff in stoich_dict[r].items() if coeff > 0) or rate_min,
        )
        k_max[r] = (
            rate_max / math.prod(c_min ** abs(coeff)
                                 for s, coeff in stoich_dict[r].items() if coeff < 0) or rate_max,
            rate_max / math.prod(c_min ** abs(coeff)
                                 for s, coeff in stoich_dict[r].items() if coeff > 0) or rate_max,
        )

    cycle_flag = reactions_in_cycles(S, reactions)

    # ------------------------------------------------------------------
    # Main loop — 100 random rate-constant draws
    # ------------------------------------------------------------------
    all_records = []

    for iteration in range(100):
        if stop_processing:
            print(f"  Stopping at iteration {iteration} due to Ctrl+C", flush=True)
            break

        # Step 1: Sample rate constants
        k_dict = {}
        for r in reactions:
            # mutable list — we may zero one entry below
            k_dict[r] = [loguniform(k_min[r][0], k_max[r][0]).rvs(),
                         loguniform(k_min[r][1], k_max[r][1]).rvs()] 

        # Step 2: Randomly make non-cycle reactions irreversible
        for r in reactions:
            if cycle_flag[r]:
                # Part of a stoichiometric cycle : must remain reversible
                k_dict[r] = (k_dict[r][0], k_dict[r][1])
                continue
            if np.random.rand() < p_zero:
                if np.random.rand() < 0.5:
                    k_dict[r][0] = 0.0
                else:
                    k_dict[r][1] = 0.0
            k_dict[r] = (k_dict[r][0], k_dict[r][1])

        # Step 3: Enforce detailed balance on cycle reactions (Wegscheider)
        cycle_reactions = [
            r for r in reactions
            if cycle_flag[r] and k_dict[r][0] > 0 and k_dict[r][1] > 0
        ]
        if cycle_reactions:
            idx     = [reactions.index(r) for r in cycle_reactions]
            S_cycle = S[:, idx]
            kf_arr  = np.array([k_dict[r][0] for r in cycle_reactions])
            kb_arr  = np.array([k_dict[r][1] for r in cycle_reactions])
            a       = np.log(kf_arr / kb_arr)
            U, s_vals, Vt = np.linalg.svd(S_cycle, full_matrices=False)
            rank    = np.sum(s_vals > TOL)
            V       = Vt[:rank].T 
            a_proj  = V @ (V.T @ a)
            delta   = a_proj - a
            kf_arr *= np.exp(+0.5 * delta)
            kb_arr *= np.exp(-0.5 * delta)
            for i, r in enumerate(cycle_reactions):
                k_dict[r] = (float(kf_arr[i]), float(kb_arr[i]))

        # Step 4: One worker task per reactant combination
        args_list = [
            (reactant_tuple, k_dict, G, order_dict,
             reactions, stoich_dict, species)
            for reactant_tuple in combinations(species, n_reactants)
        ]

        # Step 5: Parallel execution
        try:
            with Pool(processes=nproc, initializer=_worker_init) as pool:
                current_pool = pool
                for record in pool.imap_unordered(process_crn, args_list):
                    if stop_processing:
                        pool.terminate()
                        pool.join()
                        break
                    if record is not None:
                        all_records.append(record)
        except KeyboardInterrupt:
            print("  KeyboardInterrupt — terminating pool.", flush=True)
            if current_pool is not None:
                current_pool.terminate()
                current_pool.join()
                current_pool = None
            break
        finally:
            current_pool = None

    # ------------------------------------------------------------------
    # Write CRN records
    # ------------------------------------------------------------------
    if all_records:
        crns_df = pd.DataFrame(all_records)
        crns_df.to_parquet(crns_file, engine='pyarrow', compression='zstd', index=False)

    return len(all_records)


# =============================================================================
# Entry point
# =============================================================================

def main():
    signal.signal(signal.SIGINT, signal_handler)

    try:
        if sys.platform == 'win32':
            set_start_method('spawn', force=True)
        else:
            set_start_method('fork', force=True)
    except RuntimeError:
        pass

    parser = argparse.ArgumentParser(
        description=(
            'Integrate ODE for all CRNs derived from a single GML network '
            'and store results as one Parquet row per CRN.'
        )
    )
    parser.add_argument('gml_file',  type=str,
                        help='Path to the .gml network file.')
    parser.add_argument('meta_file', type=str,
                        help='Output path for the metadata .parquet file.')
    parser.add_argument('crns_file', type=str,
                        help='Output path for the CRN records .parquet file.')
    parser.add_argument('--nproc',       type=int, default=cpu_count(),
                        help='Worker processes (default: all CPUs).')
    parser.add_argument('--n_reactants', type=int, default=3,
                        help='Reactant species per CRN (default 3; '
                             'network needs >= n_reactants + 1 species).')

    args = parser.parse_args()

    if not os.path.isfile(args.gml_file):
        raise FileNotFoundError(f"GML file not found: {args.gml_file}")
    if args.n_reactants < 1:
        raise ValueError(f"--n_reactants must be >= 1, got {args.n_reactants}")

    max_procs = cpu_count() * 2
    nproc = min(args.nproc, max_procs)
    if args.nproc > max_procs:
        print(f"Warning: capped at {max_procs} processes.", flush=True)

    count = process_single_gml(
        args.gml_file,
        args.meta_file,
        args.crns_file,
        nproc,
        args.n_reactants
    )



# =============================================================================
# Windows-safe multiprocessing guard — mandatory for 'spawn' start method
# =============================================================================
if __name__ == "__main__":
    main()