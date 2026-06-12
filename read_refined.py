"""
How to read and plot refined CRN output from refine_crns.py.

This file is an annotated example / tutorial — run it directly on one CRN
or import the helper functions into your own analysis scripts.

Usage
-----
    python read_refined.py <output_dir> <filebase> <crn_index>
    python read_refined.py refined_output/ 6__283_752_965_1076 42
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['axes.spines.top']   = False
plt.rcParams['font.size'] = 13


# =============================================================================
# Reading functions
# =============================================================================

def load_crn(output_dir, filebase, crn_index):
    """
    Load all three NPZ files for one CRN.

    Returns
    -------
    meta : dict with keys:
        species, reactions, reactants, conc_grid, kf, kb,
        filebase, crn_index, switchability_degree
    final_conc : np.ndarray, shape (num_c,)*n_reactants + (n_species,)
        NaN where ODE integration failed.
    yields     : np.ndarray, same shape
        NaN where species not producible or integration failed.
    """
    tag       = f"{filebase}__{crn_index}"
    meta_path = os.path.join(output_dir, f"{tag}_meta.npz")
    conc_path = os.path.join(output_dir, f"{tag}_conc.npz")
    yld_path  = os.path.join(output_dir, f"{tag}_yields.npz")

    for p in [meta_path, conc_path, yld_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing: {p}")

    # Load meta — object arrays need allow_pickle=True
    m         = np.load(meta_path, allow_pickle=True)
    meta = {
        'species'             : list(m['species']),
        'reactions'           : list(m['reactions']),
        'reactants'           : list(m['reactants']),
        'conc_grid'           : m['conc_grid'],
        'kf'                  : m['kf'],
        'kb'                  : m['kb'],
        'filebase'            : str(m['filebase']),
        'crn_index'           : int(m['crn_index']),
        'switchability_degree': float(m['switchability_degree']),
    }

    final_conc = np.load(conc_path)['final_conc']
    yields     = np.load(yld_path)['yields']

    return meta, final_conc, yields


def get_species_slice(arr, meta, species_name):
    """
    Extract a 1-D or 2-D slice for one species from a full array.

    For 1 reactant: returns shape (num_c,)
    For 2 reactants: returns shape (num_c, num_c)
    For 3 reactants: returns shape (num_c, num_c, num_c) — use carefully

    Parameters
    ----------
    arr          : np.ndarray, shape (num_c,)*n_reactants + (n_species,)
    meta         : dict from load_crn
    species_name : str
    """
    s_idx = meta['species'].index(species_name)
    return arr[..., s_idx]   # all grid axes, one species


# =============================================================================
# Plotting functions
# =============================================================================

def plot_1reactant(meta, final_conc, yields, species_to_plot=None,
                   quantity='both'):
    """
    Plot final concentrations and/or yields vs. initial reactant concentration.

    Parameters
    ----------
    species_to_plot : list[str] or None (plot all)
    quantity        : 'conc', 'yields', or 'both'
    """
    assert len(meta['reactants']) == 1, "Use this function for 1-reactant CRNs"
    reactant  = meta['reactants'][0]
    conc_grid = meta['conc_grid']
    species   = meta['species']

    if species_to_plot is None:
        species_to_plot = species

    n_plots = (1 if quantity != 'both' else 2)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    ax_idx = 0
    if quantity in ('conc', 'both'):
        ax = axes[ax_idx]; ax_idx += 1
        for sp in species_to_plot:
            s_idx = species.index(sp)
            ax.plot(conc_grid, final_conc[:, s_idx], label=sp)
        ax.set_xlabel(f"init [{reactant}]")
        ax.set_ylabel("Final concentration")
        ax.set_title("Final concentrations")
        ax.legend(fontsize=9)

    if quantity in ('yields', 'both'):
        ax = axes[ax_idx]
        for sp in species_to_plot:
            s_idx = species.index(sp)
            y = yields[:, s_idx]
            ax.plot(conc_grid, y, label=sp)
        ax.set_xlabel(f"init [{reactant}]")
        ax.set_ylabel("Yield")
        ax.set_title("Yields")
        ax.axhline(0.5, color='k', lw=0.8, ls='--', label='y=0.5')
        ax.legend(fontsize=9)

    fig.suptitle(f"{meta['filebase']}  CRN {meta['crn_index']}  "
                 f"sw_degree={meta['switchability_degree']:.3f}", fontsize=11)
    plt.tight_layout()
    return fig


def plot_2reactant_heatmap(meta, arr, species_name, title='',
                            cmap='viridis', vmin=None, vmax=None):
    """
    Plot a 2-D heatmap of final_conc or yields for one species
    as a function of the two reactant initial concentrations.

    Parameters
    ----------
    arr          : np.ndarray, shape (num_c, num_c, n_species)
    species_name : str
    """
    assert len(meta['reactants']) == 2, "Use this for 2-reactant CRNs"
    r0, r1    = meta['reactants']
    conc_grid = meta['conc_grid']
    s_idx     = meta['species'].index(species_name)
    data      = arr[:, :, s_idx]   # shape (num_c, num_c)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(
        data.T,                  # transpose: x-axis = r0, y-axis = r1
        origin='lower',
        extent=[conc_grid[0], conc_grid[-1],
                conc_grid[0], conc_grid[-1]],
        aspect='auto',
        cmap=cmap, vmin=vmin, vmax=vmax,
    )
    plt.colorbar(im, ax=ax, label=title or species_name)
    ax.set_xlabel(f"init [{r0}]")
    ax.set_ylabel(f"init [{r1}]")
    ax.set_title(f"{species_name} — {title}\n"
                 f"{meta['filebase']} CRN {meta['crn_index']}")
    plt.tight_layout()
    return fig


def plot_2reactant_dominance(meta, yields, threshold=0.5):
    """
    Show which species is dominant (highest yield) at each grid point,
    with hatching for points where no species reaches `threshold`.

    Parameters
    ----------
    threshold : float, minimum yield to be considered chemically interesting
    """
    assert len(meta['reactants']) == 2, "Use this for 2-reactant CRNs"
    r0, r1    = meta['reactants']
    conc_grid = meta['conc_grid']
    species   = meta['species']
    n_sp      = len(species)

    # For each grid point find the dominant species (highest positive yield)
    y = yields.copy()                       # shape (num_c, num_c, n_species)
    y[~np.isfinite(y)] = -np.inf
    y[y <= 0]          = -np.inf

    dominant = np.argmax(y, axis=-1)        # shape (num_c, num_c)
    best_val = np.max(y, axis=-1)

    # Mask: no species has a positive yield
    no_product = best_val <= -np.inf

    cmap   = plt.cm.get_cmap('tab10', n_sp)
    fig, ax = plt.subplots(figsize=(5, 4))

    # Plot dominant species as coloured pixels
    rgba = cmap(dominant / max(n_sp - 1, 1))
    rgba[no_product] = [0.9, 0.9, 0.9, 1.0]   # grey for no-product points

    ax.imshow(rgba.transpose(1, 0, 2),          # transpose for correct axes
              origin='lower',
              extent=[conc_grid[0], conc_grid[-1],
                      conc_grid[0], conc_grid[-1]],
              aspect='auto')

    # Hatch over points where the dominant yield < threshold
    below_thresh = (best_val < threshold) & ~no_product
    if np.any(below_thresh):
        # Overlay a semi-transparent mask
        mask = below_thresh.astype(float)
        ax.imshow(mask.T,
                  origin='lower',
                  extent=[conc_grid[0], conc_grid[-1],
                          conc_grid[0], conc_grid[-1]],
                  aspect='auto', alpha=0.0, cmap='Greys', vmin=0, vmax=1)

    # Legend
    unique_dom = sorted(set(dominant[~no_product].ravel().tolist()))
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=cmap(i / max(n_sp - 1, 1)),
                       label=species[i])
        for i in unique_dom
    ]
    ax.legend(handles=handles, fontsize=8, loc='upper right')
    ax.set_xlabel(f"init [{r0}]")
    ax.set_ylabel(f"init [{r1}]")
    ax.set_title(f"Dominant species map\n"
                 f"{meta['filebase']} CRN {meta['crn_index']}")
    plt.tight_layout()
    return fig


# =============================================================================
# Entry point: demo for one CRN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Read and plot refined CRN output.'
    )
    parser.add_argument('output_dir', type=str)
    parser.add_argument('filebase',   type=str)
    parser.add_argument('crn_index',  type=int)
    parser.add_argument('--species',  type=str, default=None,
                        help='Comma-separated species to plot '
                             '(default: all).')
    args = parser.parse_args()

    meta, final_conc, yields = load_crn(
        args.output_dir, args.filebase, args.crn_index)

    print(f"Loaded CRN {args.filebase} index {args.crn_index}")
    print(f"  Species   : {meta['species']}")
    print(f"  Reactants : {meta['reactants']}")
    print(f"  Grid      : {len(meta['conc_grid'])} points "
          f"[{meta['conc_grid'][0]:.3f}, {meta['conc_grid'][-1]:.3f}]")
    print(f"  final_conc shape: {final_conc.shape}")
    print(f"  yields shape    : {yields.shape}")
    print(f"  sw_degree       : {meta['switchability_degree']:.4f}")

    sp_to_plot = args.species.split(',') if args.species else None

    n_reactants = len(meta['reactants'])

    if n_reactants == 1:
        fig = plot_1reactant(meta, final_conc, yields,
                             species_to_plot=sp_to_plot, quantity='both')
        plt.show()

    elif n_reactants == 2:
        # Show yield heatmaps for each species in sp_to_plot
        plot_species = sp_to_plot or meta['species']
        for sp in plot_species:
            fig = plot_2reactant_heatmap(meta, yields, sp,
                                          title='Yield', cmap='viridis',
                                          vmin=0, vmax=1)
            plt.show()

        fig = plot_2reactant_dominance(meta, yields, threshold=0.5)
        plt.show()

    elif n_reactants == 3:
        print("3-reactant CRN: 3-D data.  Example: fix reactant[2] at "
              "its middle value and plot a 2-D slice.")
        mid = len(meta['conc_grid']) // 2
        # Slice: yields[:, :, mid, :] gives shape (num_c, num_c, n_species)
        yields_slice     = yields[:, :, mid, :]
        finalconc_slice  = final_conc[:, :, mid, :]
        r2_val = meta['conc_grid'][mid]

        # Temporarily pretend this is a 2-reactant CRN for plotting
        meta2           = dict(meta)
        meta2['reactants'] = meta['reactants'][:2]
        plot_species = sp_to_plot or meta['species']
        for sp in plot_species:
            fig = plot_2reactant_heatmap(meta2, yields_slice, sp,
                                          title=f'Yield (init[{meta["reactants"][2]}]={r2_val:.2f})',
                                          cmap='viridis', vmin=0, vmax=1)
            plt.show()


if __name__ == '__main__':
    main()
