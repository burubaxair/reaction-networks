import networkx as nx
import numpy as np
from statistics import median, mode
import random
from itertools import product

def count_nodes_and_stoichiometries(graph):
    """
    Counts positive and negative stoichiometric coefficients in the reaction network graph, 
    along with the number of reaction and species nodes.
    
    Parameters:
    - graph: nx.Graph, the bipartite graph with nodes having 'bipartite' attribute 'reactions' or 'species'
    
    Returns:
    - tuple: (dict, int, int, int, int)
        - dict: Keys are reaction node labels, values are tuples 
                (number of edges with positive stoich_coeff, number of edges with negative stoich_coeff).
        - int: Number of reaction nodes.
        - int: Number of species nodes.
        - int: Total number of edges with positive stoich_coeff across the graph.
        - int: Total number of edges with negative stoich_coeff across the graph.
    """

    if not graph.nodes:
        raise ValueError("Could not determine bipartite node sets: Graph is empty")

    reaction_stoich = {}
    total_positive = 0
    total_negative = 0
    reaction_nodes = 0
    species_nodes = 0

    # Count reaction and species nodes
    for node, data in graph.nodes(data=True):
        if data.get("bipartite") == 'reactions':
            reaction_nodes += 1
        elif data.get("bipartite") == 'species':
            species_nodes += 1

    if species_nodes == 0 and reaction_nodes == 0:
            raise ValueError("No species nodes found in the graph")

    # Analyze stoichiometric coefficients for reaction nodes
    reactions = {n for n, d in graph.nodes(data=True) if d.get("bipartite") == 'reactions'}

    for reaction_node in reactions:
        positive_count = 0
        negative_count = 0
        for neighbor, edge_data in graph[reaction_node].items():
            if 'stoich_coeff' not in edge_data:
                raise ValueError(f"Edge {reaction_node}-{neighbor} missing 'stoich_coeff' attribute")
            stoich_coeff = edge_data['stoich_coeff']
            if stoich_coeff not in {-2, -1, 1, 2}:
                raise ValueError(f"Invalid stoich_coeff {stoich_coeff} on edge {reaction_node}-{neighbor}")
            if stoich_coeff > 0:
                positive_count += 1
                total_positive += 1
            elif stoich_coeff < 0:
                negative_count += 1
                total_negative += 1
        reaction_stoich[reaction_node] = (positive_count, negative_count)

    return reaction_nodes, species_nodes, reaction_stoich, total_positive, total_negative


def species_in_reactions(graph):
    """
    Analyzes the participation of species nodes in reactions by computing degrees and statistics.
    
    Parameters:
    - graph: nx.Graph, the bipartite graph with nodes having 'bipartite' attribute 'reactions' or 'species'
    
    Returns:
    - tuple: (int, dict, float, float, float, float)
        - int: Number of species nodes.
        - dict: Keys are species node labels, values are numbers of reactions in which they are involved (node degrees)
        - float: Minimum degree among species nodes.
        - float: Maximum degree among species nodes.
        - float: Median degree among species nodes.
        - float: Mode degree among species nodes.
    """
    if not graph.nodes:
        raise ValueError("No nodes found in the graph")

    species = {n for n, d in graph.nodes(data=True) if d.get("bipartite") == 'species'}
    num_species = len(species)
    
    if num_species == 0:
        raise ValueError("No species nodes found in the graph")
    
    species_degrees = {node: graph.degree(node) for node in species}
    degrees = list(species_degrees.values())
    
    min_deg = min(degrees)
    max_deg = max(degrees)
    med_deg = median(degrees)
    mod_deg = mode(degrees)
    
    return num_species, species_degrees, min_deg, max_deg, med_deg, mod_deg

def init_for_explosion_detection(graph):
    """
    Generates reaction rate constants, reaction orders, and initial concentrations for checking 
    if there is exponential explosion of concentrations
    
    Parameters:
    - graph: nx.Graph, the bipartite graph with nodes having 'bipartite' attribute 'reactions' or 'species'

    Returns:
    - reaction_constants_dict_list: a list of
          reaction_constants_dict: dictionary, reaction label -> (k_forward, k_backward)
    - reaction_orders_dict: dictionary of dictionaries, reaction label -> {species label -> reaction order}
      the reaction orders here are equal to the absolute values of the corresponding stoichiometric coefficients
    - initial_conc_dict: dictionary of initial concentrations
    """

    reactions = [n for n, d in graph.nodes(data=True) if d.get("bipartite") == 'reactions']
    species   = [n for n, d in graph.nodes(data=True) if d.get("bipartite") == 'species']

    rate_constants = [(0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]

    reaction_constants_dict_list = [dict(zip(reactions, combo)) for combo in product(rate_constants, repeat=len(reactions))]
    
    reaction_orders_dict = {r : {s : abs(int(graph[r][s].get('stoich_coeff', 0)))
                               for s in graph.neighbors(r) if graph.nodes[s].get('bipartite') == 'species'}
                               for r in reactions}

    initial_conc_dict = {s: random.uniform(0.5, 1.0) for s in species}

    return reaction_constants_dict_list, reaction_orders_dict, initial_conc_dict


def stoichiometries(graph):
    """
    Stoichiometric coefficients in the reaction network graph
    
    Parameters:
    - graph: nx.Graph, the bipartite graph with nodes having 'bipartite' attribute 'reactions' or 'species'

    Returns:
    - reaction_stoich_dict: dictionary of dictionaries, reaction label -> {species label -> stoichiometric coefficient}
    """

    if not graph.nodes:
        raise ValueError("Could not determine bipartite node sets: Graph is empty")

    return {r : {s : int(graph[r][s].get('stoich_coeff', 0))
            for s in graph.neighbors(r) if graph.nodes[s].get('bipartite') == 'species'}
            for r, d in graph.nodes(data=True) if d.get("bipartite") == 'reactions'}
