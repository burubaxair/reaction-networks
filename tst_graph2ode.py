from integrator import graph2ode, solve_ode_system, create_ode_system
from visualizer import print_graph, plot_conc_time
import pickle
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

first_step=0.1
max_step=np.inf
rtol=1e-3
atol=1e-6

# ----------------------------------------------------------------------------

with open("tst_nets/6__179_362_551_988.pkl", "rb") as f:
	G = pickle.load(f)

ode_func, species = graph2ode(G, {'r1': (0.5, 0.1), 
	                              'r2': (0.5, 0.75),
	                              'r3': (0.5, 0.35),
	                              'r4': (0.5, 0.25)}, 
                                 {'r1': {'s2': 1.0, 's3': 1.0, 's5': 2.0, 's6': 2.0},
                                  'r2': {'s2': 2.0, 's3': 1.0, 's6': 1.0},
                                  'r3': {'s1': 1.0, 's2': 1.0, 's5': 1.0, 's6': 1.0},
                                  'r4': {'s1': 2.0, 's2': 1.0,  's6': 2.0}})
initial_conc = {'s1': 0.5, 's2': 0.7, 's3': 0.9, 's5': 0.80, 's6': 0.95}

# ----------------------------------------------------------------------------

# G = nx.read_gml("tst_nets/n0.gml")

# ode_func, species = graph2ode(G, {'r1': (0.1, 0.05), 
# 	                              'r2': (0.2, 0.0)}, 
#                                  {'r1': {'A': 2, 'B': 1, 'C': 1, 'D': 1},
#                                   'r2': {'C': 1, 'E': 1}})
# initial_conc = {'A': 1.0, 'B': 1.0, 'C': 0.0, 'D': 0.0, 'E': 0.0}

# ----------------------------------------------------------------------------

print_graph(G)
print("--------------------------")
sol = solve_ode_system(ode_func, species, initial_conc, first_step, max_step, rtol, atol, t_span=(0, 20))

# # Reaction 1: 2A + B <=> C + D
# rxn1 = {
# 	'reactants' : {'A': 2, 'B': 1},   
#     'products'  : {'C': 1, 'D': 1}, 
#     'k_forward' : 0.1, 
#     'k_reverse' : 0.05
# }
# # Reaction 2: C -> E
# rxn2 = {
#     'reactants' : {'C': 1},
#     'products'  : {'E': 1},
#     'k_forward' : 0.2,
#     'k_reverse' : 0.0         # irreversible
# }
# reactions = [rxn1, rxn2]
# ode_func0, species0 = create_ode_system(reactions)
# sol0 = solve_ode_system(ode_func0, species0, initial_conc, first_step, max_step, rtol, atol, t_eval=[0,2.5,5,7.5,10,12.5,15,17.5,20], t_span=(0, 20))

# plot_conc_time(sol, species)
plt.figure()
for i, sp in enumerate(species):
    plt.plot(sol.t, sol.y[i], label=sp)
# for i, sp in enumerate(species):
#     plt.scatter(sol0.t, sol0.y[i], label=sp)    

plt.xlabel('Time')
plt.ylabel('Concentration')
plt.legend()
plt.grid(True)
plt.show()


