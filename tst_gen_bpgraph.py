from rxn_network_generator import generate_random_rxn_network, remove_isolated_species, regenerate_until_connected, generate_random_network_fixed_num_rxns
from stoichiometric_matrix import generate_stoichiometric_matrix
from visualizer import draw_reaction_graph, print_graph
from readwrite import save_network
import networkx as nx
import pickle
import json
from networkx.readwrite import json_graph

from analysis import count_nodes_and_stoichiometries, species_in_reactions

# num_species = 10
# num_species = 6

# Stoichiometric matrix: each row is a vector of the length = num_species, its elements are stoichiometric coefficients
# Different rows - different reactions
# stoichiometric_matrix = generate_stoichiometric_matrix(num_species)

# G = generate_random_rxn_network(stoichiometric_matrix, p=0.004)
# remove_isolated_species(G)

# G = regenerate_until_connected(generate_random_network_fixed_num_rxns, stoichiometric_matrix, 5)
# G, numb_attempts = regenerate_until_connected(generate_random_network_fixed_num_rxns, stoichiometric_matrix, 3)

# G = nx.read_gml("tst_nets/10__3527_10492_10970_12430_14987_15760.gml")
# G = nx.read_gml("tst_nets/6__179_362_551_988.gml")

# G = nx.read_graphml("tst_nets/6__179_362_551_988.graphml")

# with open("tst_nets/6__179_362_551_988.json", "r") as f:
# 	data = json.load(f)
# 	G = json_graph.node_link_graph(data, edges="edges")

# with open("tst_nets/6__179_362_551_988.pkl", "rb") as f:
# 	G = pickle.load(f)
with open("tst_nets/6__282_799_1110.pkl", "rb") as f:
  G = pickle.load(f)

network_code = G.graph['network_code']
print('network code', network_code)

# save_network(G, 'tst_nets/'+network_code, 'gml', 'graphml', 'json', 'pkl')

print_graph(G)

G_reactions, G_species, G_stoich, G_total_pos, G_total_neg = count_nodes_and_stoichiometries(G)

G_num_species, G_species_degrees, G_min_deg, G_max_deg, G_med_deg, G_mod_deg = species_in_reactions(G)

print('---------------')
print('Reactions:', G_reactions, 'species:', G_species)
for key, value in sorted(G_stoich.items()):
    print(f"{key}:, {value}")
print(f"pos: {G_total_pos}, neg: {G_total_neg}")

print('---------------')
print('species:', G_num_species)
for key, value in sorted(G_species_degrees.items()):
    print(f"{key}:, {value}")
print(f"degree min: {G_min_deg}, max: {G_max_deg}, median: {G_med_deg}, mode: {G_mod_deg}, ")

draw_reaction_graph(G)