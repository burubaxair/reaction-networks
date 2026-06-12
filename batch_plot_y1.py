import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
from scipy.interpolate import make_interp_spline
from read_refined import load_crn

mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['axes.spines.top']   = False
plt.rcParams['font.size'] = 13

cmap = plt.get_cmap('tab10')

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

    max_indices = np.nanargmax(yields_dense, axis=1)
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    for i, sp in enumerate(species):

        y_full = yields[:, i]
        if np.isnan(y_full).all():
            continue
        if np.nanmax(y_full) <= 1e-3:
            continue
        color = cmap(i)

        y_smooth  = yields_dense[:, i]
        y_envelope = np.where(max_indices == i, y_smooth , np.nan)

        ax.plot(conc_dense, y_smooth , color=color, alpha=0.7, lw=1.5, ls=':')
        ax.plot(conc_dense, y_envelope, color=color, alpha=1.0, lw=2, label=sp)


    ax.set_xlabel(f"Initial concentration [{reactant}]")
    ax.set_ylabel("Yield")
    ax.set_xlim(0.1, 0.9)
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color='k', lw=0.8, ls='--', label='0.5')
    ax.legend(fontsize=9)

    plt.tight_layout()
    return fig



def main():

    # in_dir = 'top1r34'
    # out_dir = 'top1r34pic'

    in_dir = 'top1r'
    out_dir = 'top1rpic'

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