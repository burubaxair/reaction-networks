import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog

import os
import networkx as nx
from analysis import stoichiometries

# -----------------------------------------------------------------------------------

gml_directory = 'valid_extra'

output_csv_file = 'valid_extra_check_mass_cons.csv'

# -----------------------------------------------------------------------------------

gml_files = os.listdir(gml_directory)
print('gml files:', len(gml_files))

with open(output_csv_file, 'w') as of:
    print('file','dim_left_nullspace', 'mass_conserving', sep=',', file=of)

for filename in gml_files:
    if not filename.endswith('.gml'):
        continue
    filepath = os.path.join(gml_directory, filename)
    filebase = filename.replace('.gml', '')
    try:
        G = nx.read_gml(filepath, destringizer=str)
    except Exception as e:
        print(f"Could not read {filename}: {e}")
        continue

    species   = [n for n, d in G.nodes(data=True) if d.get("bipartite") == 'species']
    reactions = [n for n, d in G.nodes(data=True) if d.get("bipartite") == 'reactions']
    stoich_dict = stoichiometries(G)

    species_index = {s: i for i, s in enumerate(species)}
    S = np.zeros((len(species), len(reactions)))
    for j, rname in enumerate(reactions):
        for sp, coeff in stoich_dict[rname].items():
            S[species_index[sp], j] += coeff

    # Compute left nullspace
    N = null_space(S.T)

    dim_left_nullspace = N.shape[1]
    mass_conserving = False

    if N.shape[1] > 0:
        # LP to check positivity
        n = S.shape[0]
        c = np.zeros(n)
        A_eq = S.T
        b_eq = np.zeros(S.shape[1])
        # bounds = [(1e-8, None)] * n
        eps = 1e-4
        bounds = [(eps, None)] * n


        # res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds)
        res = linprog(
            c,
            A_eq=S.T,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options = {
                "presolve": True,
            }
        )

        # mass_conserving = res.success
        if res.success:
            m = res.x
            if np.min(m) <= 1e-6:
                mass_conserving = False
            elif np.linalg.norm(S.T @ m, ord=np.inf) > 1e-9:
                mass_conserving = False
            else:
                mass_conserving = True

    with open(output_csv_file, "a") as of:
        print(filebase, f"{dim_left_nullspace},{mass_conserving}", sep=',', file=of)
