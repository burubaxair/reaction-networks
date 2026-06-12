"""
For each CRN in hysw_crns.csv, integrate the kinetic ODE and plot product
yields (non-reactant species only) versus time from t=0 to t=1.

Each plot has two subplots:
  Left  : integration starting from initial concentrations conc1
           (conditions where switch_ratio1 is maximised — S1 dominates)
  Right : integration starting from initial concentrations conc2
           (conditions where switch_ratio2 is maximised — S2 dominates)

Yield is computed at every saved time point as:
    yield_P(t) = (conc_P(t) - init_P) / max_delta_P
where max_delta_P is the LP maximum (same as compute_yields.py).
Yield is set to NaN when max_delta_P <= 0 (species not producible).

Output: one PNG per CRN, named {filebase}__{crn_index}.png, saved to outdir.

Usage
-----
    python plot_yield_trajectories.py <hysw_csv> <outdir>
                                      [--t_end 1.0]
                                      [--figsize_w 12] [--figsize_h 5]
                                      [--dpi 150]

Arguments
---------
    hysw_csv   : CSV from export_hysw_crns.py (hysw_crns.csv)
    outdir     : directory for output PNG files
    --t_end    : end time for ODE integration (default 1.0)
    --figsize_w: figure width in inches (default 12)
    --figsize_h: figure height in inches (default 5)
    --dpi      : output resolution (default 150)
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — safe for HPC / batch runs
import matplotlib.pyplot as plt
from scipy.optimize import linprog

from integrator import graph2ode, solve_ode_system
from analysis   import stoichiometries

# ODE solver parameters (same as main pipeline)
FIRST_STEP = 1e-6
MAX_STEP   = 0.1
RTOL       = 1e-3
ATOL       = 1e-6
EPS        = 1e-8   # floor for LP denominators


# =============================================================================
# Helpers
# =============================================================================

def parse_conc_str(conc_str, all_species):
    """
    Parse a pipe-separated concentration string like 's3|0.1|s4|0.5' into
    a dict {species: concentration} with 0.0 for all other species.

    Parameters
    ----------
    conc_str    : str, e.g. 's3|0.1|s4|0.5'
    all_species : list[str], full ordered species list from the network

    Returns
    -------
    dict {species: float}
    """
    init = {s: 0.0 for s in all_species}
    if not conc_str or str(conc_str).strip() == '':
        return init
    parts = str(conc_str).split('|')
    # Parts alternate: species_name, concentration_value, species_name, ...
    for i in range(0, len(parts) - 1, 2):
        sp  = parts[i].strip()
        val = float(parts[i + 1].strip())
        if sp in init:
            init[sp] = val
    return init


def compute_max_delta(N, n0, idx_P):
    """
    LP: maximum achievable delta for species idx_P from initial state n0.
    Returns (max_delta, success_flag).
    """
    n_reactions = N.shape[1]
    c      = -N[idx_P, :]
    A_ub   = -N
    b_ub   = n0
    bounds = [(None, None)] * n_reactions
    res    = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if res.status == 3:
        return np.inf, True
    if not res.success:
        return np.nan, False
    return float(-res.fun), True


def build_stoich_matrix(stoich_dict, species, reactions):
    """Build N (n_species x n_reactions) from stoich_dict."""
    n_sp  = len(species)
    n_rx  = len(reactions)
    sp_idx = {s: i for i, s in enumerate(species)}
    rx_idx = {r: j for j, r in enumerate(reactions)}
    N = np.zeros((n_sp, n_rx), dtype=np.float64)
    for r, stoich in stoich_dict.items():
        j = rx_idx[r]
        for sp, coeff in stoich.items():
            N[sp_idx[sp], j] = coeff
    return N


def integrate_and_get_yields(G, k_dict, order_dict, stoich_dict,
                              species, reactions, init_conc, t_end):
    """
    Integrate the ODE and compute yield trajectories for all product species.

    Yield is defined identically to compute_yields.py:
        yield_P(t) = (conc_P(t) - init_P) / max_delta_P
    where max_delta_P is computed by LP using the stoichiometric matrix N
    built with the canonical species order from G.nodes() — the same order
    used by compute_yields.py when producing the _ylds.parquet files.
    This guarantees that the yield at t=1 matches the stored yield values.

    Parameters
    ----------
    species     : list[str], canonical species order from G.nodes()
    init_conc   : dict {species: float}
    t_end       : float

    Returns
    -------
    t           : 1-D array of time points
    yields      : 2-D array, shape (n_species, n_time_points)
                  rows are in `species` (canonical) order.
                  NaN for species where max_delta <= 0 (not producible).
    species     : list[str], row order of yields (canonical G.nodes() order)
    """
    ode_func, ode_species = graph2ode(G, k_dict, order_dict)

    sol = solve_ode_system(
        ode_func, ode_species, init_conc,
        FIRST_STEP, MAX_STEP, RTOL, ATOL,
        t_span=(0, t_end),
        use_steady_state_event=False
    )

    t    = sol.t    # shape (n_time_points,)
    # sol.y rows are in ode_species order; we remap to canonical species order
    # so the result is consistent with compute_yields.py and _ylds.parquet.
    n_sp = len(species)
    n_t  = len(t)
    conc_canonical = np.full((n_sp, n_t), np.nan)
    for i, sp in enumerate(species):
        if sp in ode_species:
            ode_idx = ode_species.index(sp)
            conc_canonical[i, :] = sol.y[ode_idx, :]

    # Build stoichiometric matrix and n0 in canonical species order —
    # matching exactly what compute_yields.py does.
    N_canonical = build_stoich_matrix(stoich_dict, species, reactions)
    n0          = np.array([init_conc.get(sp, 0.0) for sp in species])

    # Compute max_delta for each species via LP (once, independent of time)
    max_deltas = np.array([
        compute_max_delta(N_canonical, n0, idx)[0]
        for idx in range(n_sp)
    ])

    # yields[s, t] = (conc[s,t] - init[s]) / max_delta[s]
    init_vec  = n0[:, np.newaxis]                          # (n_sp, 1)
    delta     = conc_canonical - init_vec                  # (n_sp, n_t)
    max_d_vec = max_deltas[:, np.newaxis]                  # (n_sp, 1)

    valid  = np.isfinite(max_d_vec) & (max_d_vec > 0)
    yields = np.where(valid, delta / np.where(valid, max_d_vec, 1.0), np.nan)

    return t, yields, species


# =============================================================================
# Plot for one CRN
# =============================================================================

def plot_crn(row, outdir, t_end, figsize, dpi):
    """
    Integrate and plot yield trajectories for one CRN row from hysw_crns.csv.
    Saves a PNG to outdir.
    """
    filebase  = row['filebase']
    crn_index = int(row['crn_index'])
    gml_file  = row['gml_file']
    reactions_str = None   # not in csv — read from GML
    reactants = row['reactants'].split('|')
    kf_vals   = [float(v) for v in row['kf'].split('|')]
    kb_vals   = [float(v) for v in row['kb'].split('|')]
    conc1_str = str(row.get('conc1', ''))
    conc2_str = str(row.get('conc2', ''))
    sw_degree = float(row['switchability_degree'])

    tag      = f"{filebase}__{crn_index}"
    out_path = os.path.join(outdir, f"{tag}.png")

    # Skip if already plotted
    if os.path.exists(out_path):
        print(f"  SKIP {tag}: plot already exists", flush=True)
        return True

    # ------------------------------------------------------------------
    # Load network
    # ------------------------------------------------------------------
    if not os.path.exists(gml_file):
        print(f"  ERROR {tag}: GML not found: {gml_file}", file=sys.stderr)
        return False

    try:
        G = nx.read_gml(gml_file)
    except Exception as e:
        print(f"  ERROR {tag}: reading GML: {e}", file=sys.stderr)
        return False

    species   = [n for n, d in G.nodes(data=True)
                 if d.get('bipartite') == 'species']
    reactions = [n for n, d in G.nodes(data=True)
                 if d.get('bipartite') == 'reactions']

    if len(kf_vals) != len(reactions):
        print(f"  ERROR {tag}: kf length {len(kf_vals)} != "
              f"n_reactions {len(reactions)}", file=sys.stderr)
        return False

    stoich_dict = stoichiometries(G)
    order_dict  = {r: {s: abs(c) for s, c in stoich_dict[r].items()}
                   for r in stoich_dict}
    k_dict      = {r: (float(kf_vals[j]), float(kb_vals[j]))
                   for j, r in enumerate(reactions)}

    # Identify product species: all species that are NOT reactants
    reactant_set  = set(reactants)
    product_species = [sp for sp in species if sp not in reactant_set]

    # ------------------------------------------------------------------
    # Parse initial concentrations
    # ------------------------------------------------------------------
    init1 = parse_conc_str(conc1_str, species)
    init2 = parse_conc_str(conc2_str, species)

    # Build human-readable labels for subplot titles
    def conc_label(init_conc):
        """Format non-zero concentrations as 'S3=0.1, S4=0.5'."""
        parts = [f"{sp}={v:.2g}"
                 for sp, v in init_conc.items() if v > 0]
        return ', '.join(parts) if parts else 'all zero'

    label1 = conc_label(init1)
    label2 = conc_label(init2)

    # ------------------------------------------------------------------
    # Integrate ODE for both initial conditions
    # ------------------------------------------------------------------
    try:
        t1, yields1, ode_species1 = integrate_and_get_yields(
            G, k_dict, order_dict, stoich_dict,
            species, reactions, init1, t_end)
    except Exception as e:
        print(f"  ERROR {tag} integration 1: {e}", file=sys.stderr)
        return False

    try:
        t2, yields2, ode_species2 = integrate_and_get_yields(
            G, k_dict, order_dict, stoich_dict,
            species, reactions, init2, t_end)
    except Exception as e:
        print(f"  ERROR {tag} integration 2: {e}", file=sys.stderr)
        return False

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=False)

    # Build a colour palette large enough for any number of product species.
    # tab10 (10 colours) and tab20 (20 colours) are the standard matplotlib
    # qualitative maps.  For <= 10 species tab10 gives well-separated colours;
    # for 11-20 species tab20 is used; beyond 20 we fall back to the
    # continuous 'hsv' map which always has enough distinct hues.
    n_products = len(product_species)
    if n_products <= 10:
        cmap = plt.cm.get_cmap('tab10', 10)
        colours = {sp: cmap(i / 10) for i, sp in enumerate(product_species)}
    elif n_products <= 20:
        cmap = plt.cm.get_cmap('tab20', 20)
        colours = {sp: cmap(i / 20) for i, sp in enumerate(product_species)}
    else:
        # For very large species counts spread hues evenly around the colour
        # wheel.  Avoid the last ~5% of hsv which wraps back to red.
        cmap = plt.cm.get_cmap('hsv', n_products + 1)
        colours = {sp: cmap(i / (n_products + 1))
                   for i, sp in enumerate(product_species)}

    for ax, t, yields, ode_species, label, init_conc in [
        (axes[0], t1, yields1, ode_species1, label1, init1),
        (axes[1], t2, yields2, ode_species2, label2, init2),
    ]:
        for sp in product_species:
            if sp not in ode_species:
                continue
            s_idx = ode_species.index(sp)
            y_traj = yields[s_idx, :]

            # Only plot if the trajectory has any finite positive values
            if not np.any(np.isfinite(y_traj) & (y_traj > 0)):
                continue

            ax.plot(t, y_traj, label=sp, color=colours[sp], lw=1.8)

        ax.axhline(0.5, color='k', lw=0.8, ls='--', alpha=0.5)
        ax.set_xlabel('Time')
        ax.set_ylabel('Yield')
        ax.set_title(f"Init: {label}", fontsize=9)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, ncol=2)

    fig.suptitle(
        f"{filebase}  CRN {crn_index}  "
        f"sw_degree={sw_degree:.3f}",
        fontsize=10
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    print(f"  Saved {out_path}", flush=True)
    return True


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Plot yield vs time trajectories for high_yield_switchable '
                    'CRNs at their two switching initial conditions.'
    )
    parser.add_argument('hysw_csv', type=str,
                        help='CSV from export_hysw_crns.py (hysw_crns.csv).')
    parser.add_argument('outdir',   type=str,
                        help='Output directory for PNG files.')
    parser.add_argument('--t_end',    type=float, default=1.0,
                        help='ODE integration end time (default 1.0).')
    parser.add_argument('--figsize_w', type=float, default=12.0,
                        help='Figure width in inches (default 12).')
    parser.add_argument('--figsize_h', type=float, default=5.0,
                        help='Figure height in inches (default 5).')
    parser.add_argument('--dpi',      type=int,   default=150,
                        help='Output image resolution (default 150).')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.hysw_csv)
    print(f"Loaded {len(df)} CRNs from {args.hysw_csv}", flush=True)

    figsize = (args.figsize_w, args.figsize_h)
    n_ok  = 0
    n_err = 0

    for _, row in df.iterrows():
        ok = plot_crn(row, args.outdir, args.t_end, figsize, args.dpi)
        if ok:
            n_ok += 1
        else:
            n_err += 1

    print(f"\nDone: {n_ok} plots saved, {n_err} errors.", flush=True)


if __name__ == '__main__':
    main()
