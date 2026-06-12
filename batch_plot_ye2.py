import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
from scipy.interpolate import RectBivariateSpline
from read_refined import load_crn
from matplotlib.lines import Line2D

plt.rcParams['font.size'] = 12

cmap = plt.get_cmap('tab10')

def calculate_entropy_2d(yields):
    yields_sum = np.nansum(yields, axis=-1, keepdims=True)
    p = np.divide(yields, yields_sum, out=np.full_like(yields, np.nan, dtype=np.float64), where=yields_sum!=0)
    entropy = -np.nansum(p * np.log(p + 1e-12), axis=-1)
    return entropy

def interpolate_yields_2d(conc_grid, yields, num_points=200):
    conc_dense = np.linspace(conc_grid.min(), conc_grid.max(), num_points)
    num_species = yields.shape[2]
    yields_dense = np.zeros((num_points, num_points, num_species))

    for i in range(num_species):
        Z = yields[:, :, i]

        # Handle NaNs by filling with 0
        Z_clean = np.nan_to_num(Z)

        # kx, ky = 3 for cubic smoothing
        spline = RectBivariateSpline(conc_grid, conc_grid, Z_clean, kx=3, ky=3)

        yields_dense[:, :, i] = spline(conc_dense, conc_dense)

    return conc_dense, yields_dense


def plot_2reactants(meta, final_conc, yields):
    """
    Plot final concentrations and/or yields vs. initial reactant concentration.
    """
    assert len(meta['reactants']) == 2, "Use this function for 2-reactant CRNs"
    reactants  = meta['reactants']
    conc_grid = meta['conc_grid']
    species   = meta['species']

    non_reactant_indices = [i for i, s in enumerate(species) if s not in reactants]
    product_yields = yields[:, :, non_reactant_indices]
    products = [species[i] for i in non_reactant_indices]

    x_dense, product_yields_dense = interpolate_yields_2d(conc_grid, product_yields)
    X_dense, Y_dense = np.meshgrid(x_dense, x_dense)
    z_plane = np.full(X_dense.shape, 0.5)

    entropy = calculate_entropy_2d(product_yields_dense)

    max_indices_2d = np.nanargmax(product_yields_dense, axis=2)


    fig, (ax_y, ax_e) = plt.subplots(2, 1, figsize=(5, 8), subplot_kw={'projection': '3d'})
    # ax = plt.axes(projection='3d')
    for ax in [ax_y, ax_e]:
        ax.view_init(15, 45)
        ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.grid(False)

    legend_elements = []

    for i, sp in enumerate(products):
        y_full = product_yields[:, :, i]
        if np.isnan(y_full).all():
            continue
        if np.nanmax(y_full) <= 1e-3:
            continue
        Z_dense = product_yields_dense[:, :, i]
        color = cmap(i)
        # ax.plot_surface(X_dense, Y_dense, z_plane,
        #         color='black',
        #         alpha=0.1,      # Keep it low so you can see surfaces through it
        #         shade=False,
        #         label='0.5')
        ax_y.contour3D(X_dense, Y_dense, Z_dense, 50, colors=[color], alpha=0.2)

        Z_envelope = np.where(max_indices_2d == i, Z_dense, np.nan)
        if not np.all(np.isnan(Z_envelope)):
            ax_y.plot_surface(X_dense, Y_dense, Z_envelope, color=color, alpha=0.8, shade=False)
        ax_y.contour(X_dense, Y_dense, Z_dense, levels=[0.5], colors=['black'], linestyles='--')
        line_proxy = Line2D([0], [0], color=color, lw=2, label=sp)
        legend_elements.append(line_proxy)

    ax_e.plot_surface(X_dense, Y_dense, entropy, alpha=0.8, shade=False)

    for ax in [ax_y, ax_e]:
        ax.set_xlim(0.1,0.9)
        ax.set_ylim(0.1,0.9)
        ax.set_xlabel(rf"$[{reactants[0]}]_0$")
        ax.set_ylabel(rf"$[{reactants[1]}]_0$")
    ax_y.set_zlabel('Yield')
    ax_y.set_zlim(0,1)
    ax_e.set_zlabel('Entropy')
    tick_positions = [0.1, 0.3, 0.5, 0.7, 0.9]
    for ax in [ax_y, ax_e]:
        ax.set_xticks(tick_positions)
        ax.set_yticks(tick_positions)
    ax_y.legend(handles=legend_elements, fontsize=9)
    plt.tight_layout()
    return fig

def main():

    # in_dir = 'top2r34'
    # out_dir = 'topent2r34pic'

    # in_dir = 'top2r'
    # out_dir = 'topent2rpic'

    # in_dir = 'top2r34__6__109_184'
    # out_dir = 'top2r34__6__109_184pic'

    in_dir = 'top2r34__hysw2r34min4'
    out_dir = 'top2r34__hysw2r34min4pic'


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

        fig = plot_2reactants(meta, final_conc, yields)
        fig_path = out_dir +"/"+ filebase__crn_index + ".png"
        plt.savefig(fig_path, dpi=300)
        # plt.show()
        plt.close()


if __name__ == '__main__':
    main()