import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

file3 = "conc3r_a_switch_frac_graph_props.csv"
file2 = "conc2r_a_switch_frac_graph_props.csv"
file1 = "conc1r_a_switch_frac_graph_props.csv"

df3 = pd.read_csv(file3)
df2 = pd.read_csv(file2)
df1 = pd.read_csv(file1)

print("df3", len(df3))
print("df2", len(df2))
print("df1", len(df1))
print()

dfs = [df3, df2, df1]

dataset_names = ['Three reactants', 'Two reactants', 'One reactant']  

# fig, axes = plt.subplots(3, 2, figsize=(12, 9), constrained_layout=True)
fig, axes = plt.subplots(3, 2, figsize=(7, 9), constrained_layout=True)

jitter = 0.30
alpha  = 0.30
size   = 1.5
# color = 'tab:blue'
# color = 'aquamarine'
# color = 'cyan'
color = 'paleturquoise'

# color  = '#E13F3F'        # nice warm red – works great on white and in colorblind palettes

labels = ['a', 'b', 'c', 'd', 'e', 'f']

for idx, (df, name) in enumerate(zip(dfs, dataset_names)):
    # df = pd.read_csv(fp)
    df['n_species']    = df['n_species'].astype(int)
    df['max_flow_reactants_to_nonreactants']  = df['max_flow_reactants_to_nonreactants'].astype(int)
    
    # LEFT — species
    ax = axes[idx, 0]
    vals = sorted(df['n_species'].unique())
    ax.boxplot([df[df['n_species']==v]['frac_sw'].values for v in vals],
               positions=vals, widths=0.65,
               patch_artist=True,
               boxprops=dict(facecolor='#f0f0f0', linewidth=1.2, alpha=0.5),
               medianprops=dict(color='black', linewidth=2),
               whiskerprops=dict(linewidth=1.2),
               capprops=dict(linewidth=1.2),
               flierprops=dict(marker='o', markersize=3, alpha=0.2, markeredgewidth=0))
    
    xj = df['n_species'] + np.random.uniform(-jitter, jitter, len(df))
    ax.scatter(xj, df['frac_sw'], c=color, alpha=alpha, s=size, edgecolor='k', linewidth=0.1)
    
    ax.set_xticks(vals)
    ax.set_xlabel('Number of substance nodes')
    # ax.set_ylabel('Fraction of switchable networks')
    # ax.set_title(name)
    # ax.text(-0.14, 1.1, labels[2*idx], transform=ax.transAxes,
    #         fontsize=16, fontweight='bold', va='top',
    #         bbox=dict(facecolor='white', edgecolor='none', pad=4))
    ax.text(-0.35, 1.1, labels[2*idx], transform=ax.transAxes,
            fontsize=16, fontweight='bold', va='top',
            bbox=dict(facecolor='white', edgecolor='none', pad=4))

    # remove top and right spines + grid
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(False)

    # RIGHT — reactions
    ax = axes[idx, 1]
    vals = sorted(df['max_flow_reactants_to_nonreactants'].unique())
    ax.boxplot([df[df['max_flow_reactants_to_nonreactants']==v]['frac_sw'].values for v in vals],
               positions=vals, widths=0.65,
               patch_artist=True,
               boxprops=dict(facecolor='#f0f0f0', linewidth=1.2, alpha=0.5),
               medianprops=dict(color='black', linewidth=2),
               whiskerprops=dict(linewidth=1.2),
               capprops=dict(linewidth=1.2),
               flierprops=dict(marker='o', markersize=3, alpha=0.4, markeredgewidth=0))
    
    xj = df['max_flow_reactants_to_nonreactants'] + np.random.uniform(-jitter, jitter, len(df))
    ax.scatter(xj, df['frac_sw'], c=color, alpha=alpha, s=size, edgecolor='k', linewidth=0.1)
    
    ax.set_xticks(vals)
    ax.set_xlabel('Number of reaction nodes')
    # ax.set_ylabel('Fraction of switchable networks', fontsize=13)
    # ax.set_title(name)
    # ax.text(-0.11, 1.1, labels[2*idx+1], transform=ax.transAxes,
    #         fontsize=16, fontweight='bold', va='top',
    #         bbox=dict(facecolor='white', edgecolor='none', pad=4))
    ax.text(-0.2, 1.1, labels[2*idx+1], transform=ax.transAxes,
            fontsize=16, fontweight='bold', va='top',
            bbox=dict(facecolor='white', edgecolor='none', pad=4))

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(False)

    # for ax in axes.flatten():
    #     ax.set_ylim(-0.05, 0.8)

    # for ax in axes[:, 0]:
    #     ax.set_xlim(2.5, 15.5)

    # for ax in axes[:, 1]:
    #     ax.set_xlim(2.5, 13.5)

    # for ax in axes[:-1, :].flatten():
    #     ax.set_xlabel('')

    # for ax in axes[:, 1]:
        # ax.set_ylabel('')
    for ax in axes[:,0]:
        ax.set_ylabel('Fraction of\n switchable networks', fontsize=14)

    axes[2, 0].set_xlabel('Number of substance nodes', fontsize=14)
    axes[2, 1].set_xlabel('Number of reaction nodes',   fontsize=14)

    # axes[1, 0].set_ylabel('Fraction of\n switchable networks', fontsize=14)

# plt.suptitle('Distribution of fractions of switchable networks', fontsize=18, y=0.98)
# plt.savefig('fractions_boxplot20260331')
plt.show()