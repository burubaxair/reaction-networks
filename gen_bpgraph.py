import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import random

from stoichiometric_matrix import generate_stoichiometric_matrix

def generate_reaction_graph(num_species, p=0.01):
    """
    Generates a bipartite graph corresponding to a reaction network.
    
    Parameters:
    - num_species: int, number of species nodes
    - p: float, probability of inserting a reaction node (default 0.1)
    
    Returns:
    - G: NetworkX Graph object
    - species: list of species node labels
    - reactions: list of reaction node labels
    
    Raises:
    - ValueError: if num_species < 2
    """
    
    # Validate num_species
    if num_species < 2:
        raise ValueError("Wrong number of species")

    # Stoichiometric matrix: each row is a vector of the length = num_species, its elements are stoichiometric coefficients
    # Different rows - different reactions
    stoichiometric_matrix = generate_stoichiometric_matrix(num_species)
    
    G = nx.Graph()
    species = [f's{i+1}' for i in range(num_species)]
    G.add_nodes_from(species, bipartite='species')
    
    reactions = []
    reaction_counter = 1
    for row in stoichiometric_matrix:
        if random.random() < p:
            r = f'r{reaction_counter}'
            reactions.append(r)
            G.add_node(r, bipartite='reactions')
            nonzero_indices = np.nonzero(row)
            nonzero_stoich_coeffs = row[nonzero_indices]
            for i in nonzero_indices[0]:
                G.add_edge(r, f's{i+1}', stoich_coeff=row[i])
            reaction_counter += 1
            
    # Remove isolated species nodes
    isolated_nodes = [node for node in species if G.degree(node) == 0]
    G.remove_nodes_from(isolated_nodes)
    # Update the species list to reflect only non-isolated species
    species = [node for node in species if node not in isolated_nodes]
    
    return G, species, reactions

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

# Example usage:
G, species, reactions = generate_reaction_graph(10, p=0.0003)
draw_reaction_graph(G, species, reactions)