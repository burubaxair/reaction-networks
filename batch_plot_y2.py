import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import re
from scipy.interpolate import RectBivariateSpline
from read_refined import load_crn
from matplotlib.lines import Line2D

plt.rcParams['font.size'] = 13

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

    label_dict = {sp: f"s{i+1}" for i, sp in enumerate(species)}
    print("Species labels renamed:", end=" ")
    for k,v in label_dict.items():
        print(f"{k} --> {v}", end=" ")
    print("\n")

    non_reactant_indices = [i for i, s in enumerate(species) if s not in reactants]
    product_yields = yields[:, :, non_reactant_indices]
    products = [species[i] for i in non_reactant_indices]

    x_dense, product_yields_dense = interpolate_yields_2d(conc_grid, product_yields)
    X_dense, Y_dense = np.meshgrid(x_dense, x_dense)
    z_plane = np.full(X_dense.shape, 0.5)


    max_indices_2d = np.nanargmax(product_yields_dense, axis=2)


    fig = plt.figure()
    ax = plt.axes(projection='3d')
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
        ax.contour3D(X_dense, Y_dense, Z_dense, 50, colors=[color], alpha=0.2)

        Z_envelope = np.where(max_indices_2d == i, Z_dense, np.nan)
        if not np.all(np.isnan(Z_envelope)):
            ax.plot_surface(X_dense, Y_dense, Z_envelope, color=color, alpha=0.8, shade=False)
        ax.contour(X_dense, Y_dense, Z_dense, levels=[0.5], colors=['black'], linestyles='--')
        line_proxy = Line2D([0], [0], color=color, lw=2, label=subscript_text(label_dict[sp]))
        legend_elements.append(line_proxy)


    ax.set_xlim(0.1,0.9)
    ax.set_ylim(0.1,0.9)
    ax.set_zlim(0,1)
    ax.set_xlabel(f"[{subscript_text(label_dict[reactants[0]])}]"+r'$_0$', labelpad=6)
    ax.set_ylabel(f"[{subscript_text(label_dict[reactants[1]])}]"+r'$_0$', labelpad=6)
    ax.set_zlabel('Yield')
    tick_positions = [0.1, 0.3, 0.5, 0.7, 0.9]
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.legend(handles=legend_elements, fontsize=12,loc='upper right', bbox_to_anchor=(1, 1),handlelength=0.8, handletextpad=0.4)

    plt.tight_layout()
    return fig

def main():

    # in_dir = 'top2r34'
    # out_dir = 'top2r34pic'

    # in_dir = 'top2r'
    # out_dir = 'top2rpic'
    in_dir = 'top2r_paper'
    out_dir = 'top2rpic_paper'




    for filename in os.listdir(in_dir):
        if "meta" in filename:
            # print(filename)

            filebase__crn_index = filename.rsplit("_", 1)[0]
            filebase, crn_index = filebase__crn_index.rsplit('__', 1)

            meta, final_conc, yields = load_crn(in_dir, filebase, crn_index)

            print(f"CRN {filebase} index {crn_index}")
            print(f"  Species   : {meta['species']}")
            print(f"  Reactants : {meta['reactants']}")
            # print(f"  Grid      : {len(meta['conc_grid'])} points "
            #       f"[{meta['conc_grid'][0]:.3f}, {meta['conc_grid'][-1]:.3f}]")
            # print(f"  final_conc shape: {final_conc.shape}")
            # print(f"  yields shape    : {yields.shape}")
            # print(f"  sw_degree       : {meta['switchability_degree']:.4f}")
            print()

            fig = plot_2reactants(meta, final_conc, yields)
            fig_path = out_dir +"/"+ filebase__crn_index + ".png"
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0, wspace=0)
            # plt.margins(0)
            # plt.savefig(fig_path, dpi=300)
            # plt.show()
            plt.close()


if __name__ == '__main__':
    main()