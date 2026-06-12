import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import re
from scipy.interpolate import make_interp_spline
from read_refined import load_crn

mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['axes.spines.top']   = False
plt.rcParams['font.size'] = 16

cmap = plt.get_cmap('tab10')

def subscript_text(text):
    """Convert common labels to nice LaTeX with capital S and subscript numbers"""
    text = str(text)

    # Rule 1: s1, S1, s10, S10, s123 → $S_{1}$, $S_{10}$, $S_{123}$
    # text = re.sub(r'\b[sS](\d+)\b', lambda m: f'$S_{{{m.group(1)}}}$', text)
    text = re.sub(r'\b[sS](\d+)\b', lambda m: f'$s_{{{m.group(1)}}}$', text)

    # Rule 2: Any letter immediately followed by digits → subscript the digits
    #     (e.g. v1 → v₁, H2O → H₂O, T12 → T₁₂)
    text = re.sub(r'([A-Za-z])([0-9]+)', r'\1$_{\2}$', text)

    return text

def calculate_entropy(yields):
    yields_sum = np.nansum(yields, axis=1, keepdims=True)
    p = np.divide(yields, yields_sum, out=np.full_like(yields, np.nan, dtype=np.float64), where=yields_sum!=0)
    entropy = -np.nansum(p * np.log(p + 1e-12), axis=1, keepdims=True)
    return entropy

def interpolate_yields(conc_grid, yields, num_points = 200):
    conc_dense = np.linspace(conc_grid.min(), conc_grid.max(), num_points)
    yields_dense = []

    for i in range(yields.shape[1]):
        y = yields[:, i]
        # Handle NaNs: if a column is all NaN, keep it NaN; otherwise interpolate
        if np.isnan(y).all():
            y_smooth = np.full(conc_dense.shape, np.nan)
        else:
            # We fill NaNs with 0 for the spline calculation, or skip them
            spline = make_interp_spline(conc_grid, np.nan_to_num(y), k=3)
            y_smooth = spline(conc_dense)
        yields_dense.append(y_smooth)

    yields_dense = np.array(yields_dense).T  # Shape: (200, num_species)
    return conc_dense, yields_dense

def plot_1reactant(meta, final_conc, yields):
    """
    Plot final concentrations and/or yields vs. initial reactant concentration.
    """
    assert len(meta['reactants']) == 1, "Use this function for 1-reactant CRNs"
    reactant  = meta['reactants'][0]
    conc_grid = meta['conc_grid']
    species   = meta['species']

    conc_dense, yields_dense = interpolate_yields(conc_grid, yields)
    entropy = calculate_entropy(yields_dense)

    max_indices = np.nanargmax(yields_dense, axis=1)

    fig, (ax_y, ax_e) = plt.subplots(2, 1, figsize=(6, 8),
                               gridspec_kw={'height_ratios': [3, 1]})


    for i, sp in enumerate(species):

        y_full = yields[:, i]
        if np.isnan(y_full).all():
            continue
        if np.nanmax(y_full) <= 1e-3:
            continue
        color = cmap(i)

        y_smooth  = yields_dense[:, i]
        y_envelope = np.where(max_indices == i, y_smooth , np.nan)

        ax_y.plot(conc_dense, y_smooth , color=color, alpha=0.7, lw=1.5, ls=':')
        ax_y.plot(conc_dense, y_envelope, color=color, alpha=1.0, lw=2, label=subscript_text(sp))


    ax_y.set_xlabel(f"Initial concentration [{subscript_text(reactant)}]")
    ax_y.set_ylabel("Yield")
    ax_y.set_xlim(0.1, 0.9)
    ax_y.set_ylim(0, 1)
    ax_y.axhline(0.5, color='k', lw=1.0, ls='--', label='0.5')
    # ax_y.legend(fontsize=12)
    ax_y.legend(ncol=6, loc='upper center', fontsize=14, handlelength=0.8, handletextpad=0.4, columnspacing=1.0)

    ax_e.plot(conc_dense, entropy)

    ax_e.set_xlabel(f"Initial concentration [{subscript_text(reactant)}]")
    ax_e.set_ylabel("Entropy")
    ax_e.set_xlim(0.1, 0.9)
    # ax_e.set_ylim(0, 2.2)
    plt.tight_layout()
    return fig



def main():

    # in_dir = 'top1r34'
    # out_dir = 'topent1r34pic'

    # in_dir = 'top1r'
    # out_dir = 'topent1rpic'

    in_dir = 'top1r_paper'
    out_dir = 'topent1rpic_paper'

    for filename in os.listdir(in_dir):
        if "meta" in filename:
            print(filename)

            filebase__crn_index = filename.rsplit("_", 1)[0]
            filebase, crn_index = filebase__crn_index.rsplit('__', 1)

            meta, final_conc, yields = load_crn(in_dir, filebase, crn_index)

            print(f"  CRN {filebase} index {crn_index}")
            print(f"  Species   : {meta['species']}")
            print(f"  Reactants : {meta['reactants']}")
            print(f"  Grid      : {len(meta['conc_grid'])} points "
                  f"[{meta['conc_grid'][0]:.3f}, {meta['conc_grid'][-1]:.3f}]")
            print(f"  final_conc shape: {final_conc.shape}")
            print(f"  yields shape    : {yields.shape}")
            print(f"  sw_degree       : {meta['switchability_degree']:.4f}")


            n_reactants = len(meta['reactants'])

            fig = plot_1reactant(meta, final_conc, yields)
            fig_path = out_dir +"/"+ filebase__crn_index + ".png"
            plt.savefig(fig_path, dpi=300)
            # plt.show()
            plt.close()




if __name__ == '__main__':
    main()