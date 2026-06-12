import os
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams["axes.spines.right"] = False
mpl.rcParams["axes.spines.top"] = False


data_full = np.load("../nets/species_reactions_histograms_20260110.npz")
data_sub = np.load("species_reactions_histograms_20260514.npz")
species_support   = data_full["species_support"]
reactions_support = data_full["reactions_support"]

full_species_hist = data_full["full_species_hist"]
sub_species_hist  = data_sub["sub_species_hist"]

full_react_hist = data_full["full_react_hist"]
sub_react_hist  = data_sub["sub_react_hist"]

print("full_species_hist")
print(full_species_hist)

print("sub_species_hist")
print(sub_species_hist)

print("full_react_hist")
print(full_react_hist)

print("sub_react_hist")
print(sub_react_hist)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

width = 0.35

# ---- species histogram ----
ax1.bar(species_support - width/2, full_species_hist,          color='tab:blue',   alpha=0.7, width=width, label="Full dataset")
ax1.bar(species_support + width/2, sub_species_hist, color='tab:orange', alpha=0.7,  width=width, label="Processed subset")

ax1.set_xlabel('Number of reaction nodes per substance node', fontsize=14)
ax1.set_ylabel('Probability density', fontsize=14)
ax1.set_xticks(species_support)
ax1.tick_params(axis='x', labelsize=14)
ax1.tick_params(axis='y', labelsize=14)
ax1.legend()
ax1.set_xlim(0.1, 10.0)

ax1.text(-0.12, 1.12, 'a', transform=ax1.transAxes,
         fontsize=22, fontweight='bold', va='top', ha='right')

width = 0.21
# ---- reactions histogram ----
ax2.bar(reactions_support - width/2, full_react_hist,          color='tab:blue',   alpha=0.7, width=width, label="Full dataset")
ax2.bar(reactions_support + width/2, sub_react_hist, color='tab:orange', alpha=0.7,  width=width, label="Processed subset")

ax2.set_xlabel('Number of substance nodes per reaction node', fontsize=14)
ax2.set_ylabel('Probability density', fontsize=14)
ax2.set_xticks(reactions_support)
ax2.tick_params(axis='x', labelsize=14)
ax2.tick_params(axis='y', labelsize=14)
ax2.legend()
ax2.set_xlim(1, 7)

ax2.text(-0.12, 1.12, 'b', transform=ax2.transAxes,
         fontsize=22, fontweight='bold', va='top', ha='right')

plt.tight_layout()

plt.savefig(f'species_reactions_hist20260514', dpi=300)

plt.show()



