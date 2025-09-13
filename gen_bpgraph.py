import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import random
from tqdm import tqdm
import os

from stoichiometric_matrix import generate_stoichiometric_matrix

def generate_many_networks(num_species, max_num_iter, save_path=None):
    """
    Generates many bipartite graphs corresponding to a reaction network in a given number of iterations.
    
    Parameters:
    - num_species: int, number of species nodes
    - max_num_iter: int, maximum number of iterations
    
    Returns:
    - list_G: list of dictionaries, where:
        > G: NetworkX Graph object
        > species: list of species node labels
        > reactions: list of reaction node labels
    
    """
    
    # Validate num_species
    if num_species < 2:
        raise ValueError("Wrong number of species")

    # Stoichiometric matrix: each row is a vector of the length = num_species, its elements are stoichiometric coefficients
    # Different rows - different reactions
    stoichiometric_matrix = generate_stoichiometric_matrix(num_species)
    
    rxn_networks = set()
    num_connected = 0

    for i in tqdm(range(max_num_iter)):
        num_rxn_nodes = random.randint(5, 10)
        G, species, reactions, network_code = generate_random_rxn_network(stoichiometric_matrix, 
                                                                                 num_rxn_nodes, 
                                                                                 connected=True
                                                                                 )
        # here unique_network_code is hashable rxn network identifier

        rxn_network_dict = {
            'G': G,
            'species': species,
            'reactions': reactions,
        }

        network_code_str = "_".join([str(x) for x in network_code])

        G.graph['network_code'] = network_code_str

        if nx.is_connected(G): num_connected += 1
        
        if not save_path is None:
            # TODO save network itself, network_code, species and reactions.
            if not os.path.exists(save_path):
                raise ValueError(f'dir doesnt exist: {save_path}')
            else:
                if not network_code_str in rxn_networks:
                    rxn_networks.add(network_code_str)

                    # save
                    filepath = os.path.join(save_path, f"{network_code_str}.graphml")
                    nx.write_graphml(G, filepath)
                    # print(f'saved to: {filepath}')
    print()
    print(f'Sampled {len(rxn_networks)} unique rxn networks \n')
    print(f'fraction of connected rxn_networks {round(num_connected/len(rxn_networks), 2)}')
    



def generate_random_rxn_network(stoichiometric_matrix, q, connected=False):
    """
    Generates a bipartite graph corresponding to a reaction network.
    
    Parameters:
    - stoichiometric_matrix: np ndarray, exhaustive list of reaction networks
    
    Returns:
    - G: NetworkX Graph object
    - species: list of species node labels
    - reactions: list of reaction node labels
    - activated_rxn_indeces: tuple of activated rxn_indeces, this is needed to check if two networks are identical or not.
    
    """

    

    if connected:
        is_connected = False

        while not is_connected:
            G, species, reactions, activated_rxn_indeces = generate_random_rxn_network(stoichiometric_matrix, q, connected=False)
            
            is_connected = False
            if G.number_of_nodes() > 0:
                is_connected = nx.is_connected(G)
    
    else:
        num_species = len(stoichiometric_matrix[0])
    
        G = nx.Graph()
        species = [f's{i+1}' for i in range(num_species)]
        G.add_nodes_from(species, bipartite='species')
        
        rxn_indeces = list(range(len(stoichiometric_matrix)))

        activated_rxn_indeces = random.sample(rxn_indeces, q)
        activated_rxn_indeces = sorted(activated_rxn_indeces) # this is needed so that we don't sample identical rxn networks

        reactions = []
        reaction_counter = 1
        for row_idx in activated_rxn_indeces:
            row = stoichiometric_matrix[row_idx]
            r = f'r{reaction_counter}'
            reactions.append(r)
            G.add_node(r, bipartite='reactions')
            nonzero_indices = np.nonzero(row)
            nonzero_stoich_coeffs = row[nonzero_indices]
            for i in nonzero_indices[0]:
                G.add_edge(r, f's{i+1}', stoich_coeff=row[i])
            reaction_counter += 1
                
        # Remove isolated species nodes
        # isolated_nodes = [node for node in species if G.degree(node) == 0]
        # G.remove_nodes_from(isolated_nodes)

        # Update the species list to reflect only non-isolated species
        # species = [node for node in species if node not in isolated_nodes]
    
    return G, species, reactions, tuple(activated_rxn_indeces)

def draw_reaction_graph(G, species, reactions):
    """
    Draws a bipartite graph with reactions as squares aligned horizontally and species as circles
    positioned to minimize edge lengths. Edge labels show stoichiometric coefficients.
    
    Parameters:
    - G: NetworkX Graph object
    - species: list of species node labels
    - reactions: list of reaction node labels
    """
    if not reactions:
        raise ValueError("No reactions")

    # Initial positions: reactions horizontally uniform at y=0
    pos = {}
    if len(reactions) > 0:
        x_vals = np.linspace(0, 1, len(reactions))
        for i, r in enumerate(reactions):
            pos[r] = (x_vals[i], 0)
    
    # Use spring layout to position species, fixing reactions
    pos = nx.spring_layout(G, pos=pos, fixed=reactions if len(reactions) > 0 else None,
                           k=1.0 / np.sqrt(G.number_of_nodes() + 1), iterations=500)
    
    # Plot the graph
    plt.figure(figsize=(12, 8))
    # Draw species as circles
    nx.draw_networkx_nodes(G, pos, nodelist=species, node_shape='o', node_color='lightblue', node_size=600)
    # Draw reactions as squares
    nx.draw_networkx_nodes(G, pos, nodelist=reactions, node_shape='s', node_color='lightgreen', node_size=600)
    # Draw edges
    nx.draw_networkx_edges(G, pos, edge_color='gray')
    # Draw node labels
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
    # Draw edge labels (stoichiometric coefficients)
    edge_labels = nx.get_edge_attributes(G, 'stoich_coeff')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
    
    plt.title(f"Reaction network: {len(species)} Species (circles) and {len(reactions)} Reactions (squares)")
    plt.axis('off')
    plt.show()

def main():
    # Example usage:
    num_iters = 3000
    num_species = 10

    SAVE_DIR = '/mnt/nvme2n1/reaction-networks/generated_networks'

    print(f'num of species = {num_iters}')
    print(f'max num of iterations = {num_iters}', '\n')
    
    generate_many_networks(num_species, num_iters, save_path=SAVE_DIR)
    

if __name__ == "__main__":
    main()
