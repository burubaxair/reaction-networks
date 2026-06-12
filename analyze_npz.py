import numpy as np

# Main tensor layout:
# num_kinetic_rate_const_sets × num_species × num_reactant_sets × num_concentration_sets

# Load the dataset and inspect structure

data = np.load("cons2r/8__2111_3289_4652_4989_5150.npz", allow_pickle=True)

print("Keys in file:")
for k in data.files:
    print(k, data[k].shape, data[k].dtype)
print()

species = data["species"]
print("Species:", len(species), ":", species)

reactions = data["reactions"]
print("Reactions:", len(reactions), ":", reactions)

reactant_sets = data["reactant_sets"]
# print("Reactant sets:", len(reactant_sets))
# print(reactant_sets)

concentration_sets = data["concentration_sets"]
# print("Concentration sets:", len(concentration_sets))
# print(concentration_sets)

rate_constants = data["rate_constants"]
# print("Rate constants:", rate_constants.shape)
# print(rate_constants)

final_conc = data["final_concentrations"]  # shape (K, S, R, C)
print("Final concentrations:", final_conc.shape)
# print(final_conc)

threshold = 1e-12
mask = np.any(final_conc > threshold, axis=(1, 2, 3))
final_conc_nonzero = final_conc[mask]
print("Final concentrations, non zero:", final_conc_nonzero.shape)
# print(final_conc_nonzero)

counts = np.sum(final_conc > 1e-12, axis=(1,2,3))
print("counts", len(counts), counts)
species_activity = np.any(final_conc > 1e-12, axis=(0,2,3))
print("species_activity", len(species_activity), species_activity)



print()
print()
print()
# Basic dataset statistics

print("Kinetic constant sets:", rate_constants.shape[0])
print("Reactant sets:", reactant_sets.shape[0])
print("Concentration sets:", concentration_sets.shape[0])



# print()

# # Examine one kinetic parameter set

# kset = 0

# for i, r in enumerate(reactions):
#     kf, kb = rate_constants[kset, i]
#     print(r, "kf=", kf, "kb=", kb)

# print()

# Inspect concentration outcome for one experiment

k = 79
r = 20
c = 22

print("Reactants:", species[reactant_sets[r]])
print("Initial concentrations:", concentration_sets[c])

result = final_conc[k, :, r, c]
print("Final concentrations:")
for s, val in zip(species, result):
    print(s, val)
print()

# Detect which species formed

threshold = 1e-12

formed = result > threshold

print("Formed species:")
for s in species[formed]:
    print(s)