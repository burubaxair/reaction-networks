from rxn_network_generator import generate_random_rxn_network, remove_isolated_species, regenerate_until_connected, generate_random_network_fixed_num_rxns
from stoichiometric_matrix import generate_stoichiometric_matrix
from visualizer import draw_reaction_graph, print_graph
from readwrite import save_network
import networkx as nx
import pickle
import json
from networkx.readwrite import json_graph

# num_species = 10
num_species = 6

# Stoichiometric matrix: each row is a vector of the length = num_species, its elements are stoichiometric coefficients
# Different rows - different reactions
stoichiometric_matrix = generate_stoichiometric_matrix(num_species)

# G = generate_random_rxn_network(stoichiometric_matrix, p=0.0002)
# remove_isolated_species(G)

# G = regenerate_until_connected(generate_random_network_fixed_num_rxns, stoichiometric_matrix, 5)
# G = regenerate_until_connected(generate_random_network_fixed_num_rxns, stoichiometric_matrix, 3)

# G = nx.read_gml("tst_nets/91_5945_6314_10443_11950.gml")
# G = nx.read_gml("tst_nets/481_599_689.gml")
# G = nx.read_gml("tst_nets/623_701_826.gml")

# G = nx.read_graphml("tst_nets/91_5945_6314_10443_11950.graphml")
# G = nx.read_graphml("tst_nets/481_599_689.graphml")
# G = nx.read_graphml("tst_nets/623_701_826.graphml")

# with open("tst_nets/91_5945_6314_10443_11950.json", "r") as f:
# 	data = json.load(f)
# 	G = json_graph.node_link_graph(data, edges="edges")
# with open("tst_nets/481_599_689.json", "r") as f:
# 	data = json.load(f)
# 	G = json_graph.node_link_graph(data, edges="edges")
# with open("tst_nets/623_701_826.json", "r") as f:
# 	data = json.load(f)
# 	G = json_graph.node_link_graph(data, edges="edges")

# with open("tst_nets/91_5945_6314_10443_11950.pkl", "rb") as f:
# 	G = pickle.load(f)
# with open("tst_nets/481_599_689.pkl", "rb") as f:
# 	G = pickle.load(f)
with open("tst_nets/623_701_826.pkl", "rb") as f:
	G = pickle.load(f)

network_code = G.graph['network_code']
print('network code', network_code)

# save_network(G, 'tst_nets/'+network_code, 'gml', 'graphml', 'json', 'pkl')

print_graph(G)
draw_reaction_graph(G)
