import networkx as nx
import numpy as np
import random

def generate_random_rxn_network(stoichiometric_matrix, p=0.01):
    """
    Generates a bipartite graph corresponding to a reaction network.
    The network is generated from a stoichiometric matrix, each row of which is a vector of the length = num_species, 
    its elements are stoichiometric coefficients for a single reaction.
    The matrix has as many rows as there are possibilities for a single reaction between num_species species.
    The code goes through the rows of the matrix, and adds a reaction to the resulting network with probability p
    The number of reactions and species in the resulting network depends on p
    
    Parameters:
    - stoichiometric_matrix: np.ndarray with dtype int8, the stoichiometric matrix 
    - p: float, probability of inserting a reaction node (default 0.01)
    
    Returns:
    - G: NetworkX Graph object having a graph-level attribute:
        - network_code: string composed of indices of sampled reaction nodes from the stoichiometric_matrix
    """

    num_species = stoichiometric_matrix.shape[1] if stoichiometric_matrix.size > 0 else 0
    G = nx.Graph()
    species = [f's{i+1}' for i in range(num_species)]
    G.add_nodes_from(species, bipartite='species')
    
    reactions = []
    network_code_list = []
    reaction_counter = 1
    for (row_idx,row) in enumerate(stoichiometric_matrix):
        if random.random() < p:
            r = f'r{reaction_counter}'
            reactions.append(r)
            network_code_list.append(row_idx)
            G.add_node(r, bipartite='reactions')
            nonzero_indices = np.nonzero(row)
            nonzero_stoich_coeffs = row[nonzero_indices]
            for i in nonzero_indices[0]:
                G.add_edge(r, f's{i+1}', stoich_coeff=row[i])
            reaction_counter += 1
            
    G.graph['network_code'] = str(num_species) + "__" + "_".join([str(x) for x in network_code_list])
    
    return G


def generate_random_network_fixed_num_rxns(stoichiometric_matrix, q):
    """
    Generates a bipartite graph corresponding to a reaction network.
    The network is generated from a stoichiometric matrix, each row of which is a vector of the length = num_species, 
    its elements are stoichiometric coefficients for a single reaction.
    The matrix has as many rows as there are possibilities for a single reaction between num_species species.
    The code goes through the rows of the matrix, and adds a reaction to the resulting network with probability p
    The number of reactions and species in the resulting network depends on p
    
    Parameters:
    - stoichiometric_matrix: np.ndarray with dtype int8, the stoichiometric matrix 
    - p: float, probability of inserting a reaction node (default 0.01)
    
    Returns:
    - G: NetworkX Graph object having a graph-level attribute:
        - network_code: string composed of indices of sampled reaction nodes from the stoichiometric_matrix
    Raises:
    - ValueError: If q exceeds the number of possible reactions
    """

    num_reactions, num_species = stoichiometric_matrix.shape if stoichiometric_matrix.size > 0 else (0, 0)
    if q > num_reactions:
        raise ValueError("q cannot exceed number of possible reactions")
        
    G = nx.Graph()
    species = [f's{i+1}' for i in range(num_species)]
    G.add_nodes_from(species, bipartite='species')
    
    rxn_indices = list(range(num_reactions))
    activated_rxn_indices = random.sample(rxn_indices, q)
    activated_rxn_indices = sorted(activated_rxn_indices) # this is needed so that we don't sample identical rxn networks

    reactions = []
    reaction_counter = 1
    for row_idx in activated_rxn_indices:
        row = stoichiometric_matrix[row_idx]
        r = f'r{reaction_counter}'
        reactions.append(r)
        G.add_node(r, bipartite='reactions')
        nonzero_indices = np.nonzero(row)
        nonzero_stoich_coeffs = row[nonzero_indices]
        for i in nonzero_indices[0]:
            G.add_edge(r, f's{i+1}', stoich_coeff=row[i])
        reaction_counter += 1

    G.graph['network_code'] = str(num_species) + "__" + "_".join([str(x) for x in activated_rxn_indices])
    
    return G


def remove_isolated_species(G):
    """
    Removes isolated species (species nodes with no edges) from the input graph.
    Modifies the original graph in-place.
    
    Parameters:
    - G: NetworkX Graph object having a graph-level attribute:
        - network_code: string composed of indices of sampled reaction nodes from the stoichiometric_matrix
    
    Returns:
        None (modifies graph in-place)
    """

    species = set(n for n, d in G.nodes(data=True) if d['bipartite'] == 'species')
    isolated_nodes = [node for node in species if G.degree(node) == 0]
    G.remove_nodes_from(isolated_nodes)

    return None


def regenerate_until_connected(generator, *gen_args, max_attempts=1000, **gen_kwargs):
    """
    Repeatedly generates graphs using the provided generator until a connected one is produced.
    
    Args:
    - generator: a function that generates a NetworkX graph
    - *gen_args: positional arguments to pass to the generator
    - max_attempts: int, maximum number of attempts before raising an error (default: 1000)
        **gen_kwargs: keyword arguments to pass to the generator
    
    Returns:
        A connected NetworkX graph.
    
    Raises:
        ValueError: If no connected graph is generated after max_attempts.
    """
    for i in range(max_attempts):
        G = generator(*gen_args, **gen_kwargs)
        if len(G) == 0 or nx.is_connected(G):  # Empty graph is considered valid
            # print('number of attempts:', i+1)
            return G, i+1
    raise ValueError(f"Failed to generate a connected graph after {max_attempts} attempts")
