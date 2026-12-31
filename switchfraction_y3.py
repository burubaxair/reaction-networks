import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# csv_files_3 = [
#     'conc3r_stats.csv',
#     'conc3r34_stats.csv'
# ]

# csv_files_2 = [
#     'conc2r_stats.csv',
#     'conc2r34_stats.csv',
# ]

csv_files_3 = [
    'conc3r_no_dead_stats.csv',
    'conc3r34_no_dead_stats.csv'
]

csv_files_2 = [
    'conc2r_no_dead_stats.csv',
    'conc2r34_no_dead_stats.csv',
]

csv_files_1 = [
    'conc1r_stats.csv',
    'conc1r34_stats.csv'
]

# result_column = 'frac_switchable'
result_column = 'frac_high_yield_sw'

df3 = pd.concat(pd.read_csv(f) for f in csv_files_3)
df2 = pd.concat(pd.read_csv(f) for f in csv_files_2)
df1 = pd.concat(pd.read_csv(f) for f in csv_files_1)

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

def print_medians(bp):
    medians = [line.get_ydata()[0] for line in bp['medians']]
    for v, med in zip(vals, medians):
        print(f"Position {v}: Median = {med}")

for idx, (df, name) in enumerate(zip(dfs, dataset_names)):
    # df = pd.read_csv(fp)
    df['n_species']    = df['n_species'].astype(int)
    df['n_reactions']  = df['n_reactions'].astype(int)
    
    # LEFT — species
    ax = axes[idx, 0]
    vals = sorted(df['n_species'].unique())
    bp_species = ax.boxplot([df[df['n_species']==v][result_column].values for v in vals],
               positions=vals, widths=0.65,
               patch_artist=True,
               boxprops=dict(facecolor='#f0f0f0', linewidth=1.2, alpha=0.5),
               medianprops=dict(color='black', linewidth=2),
               whiskerprops=dict(linewidth=1.2),
               capprops=dict(linewidth=1.2),
               flierprops=dict(marker='o', markersize=3, alpha=0.2, markeredgewidth=0))
    print(name)
    print("Species")
    print_medians(bp_species)
    
    xj = df['n_species'] + np.random.uniform(-jitter, jitter, len(df))
    ax.scatter(xj, df[result_column], c=color, alpha=alpha, s=size, edgecolor='k', linewidth=0.1)
    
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
    vals = sorted(df['n_reactions'].unique())
    bp_reactions = ax.boxplot([df[df['n_reactions']==v][result_column].values for v in vals],
               positions=vals, widths=0.65,
               patch_artist=True,
               boxprops=dict(facecolor='#f0f0f0', linewidth=1.2, alpha=0.5),
               medianprops=dict(color='black', linewidth=2),
               whiskerprops=dict(linewidth=1.2),
               capprops=dict(linewidth=1.2),
               flierprops=dict(marker='o', markersize=3, alpha=0.4, markeredgewidth=0))
    print("Reactions")
    print_medians(bp_reactions)
    print()

    xj = df['n_reactions'] + np.random.uniform(-jitter, jitter, len(df))
    ax.scatter(xj, df[result_column], c=color, alpha=alpha, s=size, edgecolor='k', linewidth=0.1)
    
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

    for ax in axes.flatten():
        ax.set_ylim(-0.005, 0.7)

    for ax in axes[:, 0]:
        ax.set_xlim(2.5, 15.5)

    for ax in axes[:, 1]:
        ax.set_xlim(1.5, 13.5)

    for ax in axes[:-1, :].flatten():
        ax.set_xlabel('')

    # for ax in axes[:, 1]:
        # ax.set_ylabel('')
    for ax in axes[:,0]:
        ax.set_ylabel('Fraction of\n switchable networks', fontsize=14)

    axes[2, 0].set_xlabel('Number of substance nodes', fontsize=14)
    axes[2, 1].set_xlabel('Number of reaction nodes',   fontsize=14)

    # axes[1, 0].set_ylabel('Fraction of\n switchable networks', fontsize=14)

# plt.suptitle('Distribution of fractions of switchable networks', fontsize=18, y=0.98)
# plt.savefig('fractions_boxplot_hy_20260515')

# no dead substrates
plt.savefig('fractions_boxplot_hy_20261228', dpi=300)
plt.show()