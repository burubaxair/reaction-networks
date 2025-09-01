import networkx as nx
import re


def reactions_to_string(reaction_list):
    """
    Convert a list of reaction dictionaries to a list of string representations.
    
    Parameters:
    - reaction_list: List of dicts, each with 'reactants', 'products', 'k_forward', 'k_reverse'.
      Reactants and products are dicts of {species: stoich_coeff}.
    
    Returns:
    - List of strings in the format 
    '[reactants] <=> [products], k_forward = X, k_reverse = Y' for reversible reactions, or 
    '[reactants] -> [products], k_forward = X' for irreversible.
    """
    result = []
    for rxn in reaction_list:
        # Build reactant string
        reactants = sorted(rxn['reactants'].items())
        reactant_str = " + ".join(
            f"{coeff}{sp}" if coeff != 1 else sp for sp, coeff in reactants
        ) or "0"
        # Build product string
        products = sorted(rxn['products'].items())
        product_str = " + ".join(
            f"{coeff}{sp}" if coeff != 1 else sp for sp, coeff in products
        ) or "0"
        # Determine arrow and rate constants
        if rxn['k_reverse'] > 1e-10:
            arrow = "<=>"
            rate_str = f"k_forward = {rxn['k_forward']}, k_reverse = {rxn['k_reverse']}"
        else:
            arrow = "->"
            rate_str = f"k_forward = {rxn['k_forward']}"
        # Combine into full string
        reaction_str = f"{reactant_str} {arrow} {product_str}, {rate_str}"
        result.append(reaction_str)
    return result

import re


def string_to_reactions(reaction_strings):
    """
    Convert a list of string representations to a list of reaction dictionaries.
    
    Parameters:
    - reaction_strings: List of strings in the format 
    '[reactants] <=> [products], k_forward = X, k_reverse = Y' or 
    '[reactants] -> [products], k_forward = X'.
    
    Returns:
    - List of dicts, each with 'reactants', 'products', 'k_forward', 'k_reverse'.
    """
    result = []
    for s in reaction_strings:
        rxn = {'reactants': {}, 'products': {}, 'k_forward': 0.0, 'k_reverse': 0.0}
        # Split into equation and rate constants
        parts = [p.strip() for p in s.split(',')]
        if len(parts) < 2:
            raise ValueError(f"Invalid reaction string: {s}")
        equation, *rate_parts = parts
        
        # Determine arrow and split equation
        if "<=>" in equation:
            arrow = "<=>"
            reactants_str, products_str = [p.strip() for p in equation.split("<=>")]
        elif "->" in equation:
            arrow = "->"
            reactants_str, products_str = [p.strip() for p in equation.split("->")]
        else:
            raise ValueError(f"Invalid arrow in reaction string: {s}")
        
        # Parse reactants
        if reactants_str != "0":
            for term in [r.strip() for r in reactants_str.split("+")]:
                match = re.match(r'^(\d+)?([A-Za-z][A-Za-z0-9_]*)$', term)
                if not match:
                    raise ValueError(f"Invalid reactant term: {term}")
                coeff, sp = match.groups()
                coeff = int(coeff) if coeff else 1
                rxn['reactants'][sp] = coeff
        
        # Parse products
        if products_str != "0":
            for term in [p.strip() for p in products_str.split("+")]:
                match = re.match(r'^(\d+)?([A-Za-z][A-Za-z0-9_]*)$', term)
                if not match:
                    raise ValueError(f"Invalid product term: {term}")
                coeff, sp = match.groups()
                coeff = int(coeff) if coeff else 1
                rxn['products'][sp] = coeff
        
        # Parse rate constants
        for part in rate_parts:
            if "k_forward" in part:
                rxn['k_forward'] = float(part.split("=")[1].strip())
            elif "k_reverse" in part:
                rxn['k_reverse'] = float(part.split("=")[1].strip())
        
        result.append(rxn)
    return result


def reactions_to_graph(reaction_list, reaction_labels=None):
    """
    Convert a list of reaction dictionaries to a directed bipartite graph.
    
    Parameters:
    - reaction_list: List of dicts, each with 'reactants', 'products', 'k_forward', 'k_reverse'.
      Reactants and products are dicts of {species: stoich_coeff}.
    - reaction_labels: Optional list of strings for reaction node labels. If None, uses 'rxn1', 'rxn2', etc.
    
    Returns:
    - G: nx.DiGraph, bipartite with reaction nodes (bipartite='reaction') and species nodes (bipartite='species').
      Edges: species -> reaction for reactants, reaction -> species for products.
      For reversible reactions (k_reverse > 1e-10), includes reverse edges: species -> reaction for products,
      reaction -> species for reactants. Only species -> reaction edges have 'stoich_coeff' attribute.
    """
    if reaction_labels is None:
        reaction_labels = [f'rxn{i+1}' for i in range(len(reaction_list))]

    G = nx.DiGraph()
    # Add reaction nodes
    for rxn_label, rxn in zip(reaction_labels, reaction_list):
        G.add_node(rxn_label, k_forward=rxn['k_forward'], k_reverse=rxn['k_reverse'], bipartite='reaction')
    # Collect all species
    species = set()
    for rxn in reaction_list:
        species.update(rxn['reactants'].keys())
        species.update(rxn['products'].keys())
    # Add species nodes
    for sp in species:
        G.add_node(sp, bipartite='species')
    # Add edges
    for rxn_label, rxn in zip(reaction_labels, reaction_list):
        # Forward direction: reactants -> reaction (with stoich_coeff), reaction -> products (no stoich_coeff)
        for sp, stoich_coeff in rxn['reactants'].items():
            G.add_edge(sp, rxn_label, stoich_coeff=stoich_coeff, direction='forward')
        for sp in rxn['products'].keys():
            G.add_edge(rxn_label, sp, direction='forward')
        # Reverse direction (if k_reverse > 1e-10): products -> reaction (with stoich_coeff), reaction -> reactants (no stoich_coeff)
        if rxn['k_reverse'] > 1e-10:
            for sp, stoich_coeff in rxn['products'].items():
                G.add_edge(sp, rxn_label, stoich_coeff=stoich_coeff, direction='reverse')
            for sp in rxn['reactants'].keys():
                G.add_edge(rxn_label, sp, direction='reverse')
    return G

def graph_to_reactions(G):
    """
    Convert a directed bipartite graph back to a list of reaction dictionaries.
    
    Parameters:
    - G: nx.DiGraph as created by reactions_to_graph.
    
    Returns:
    - reaction_list: List of dicts, each with 'reactants', 'products', 'k_forward', 'k_reverse'.
    """
    reaction_nodes = [n for n in G.nodes if G.nodes[n]['bipartite'] == 'reaction']
    reaction_list = []
    for rxn_label in sorted(reaction_nodes):
        rxn = {}
        rxn['k_forward'] = G.nodes[rxn_label]['k_forward']
        rxn['k_reverse'] = G.nodes[rxn_label]['k_reverse']
        reactants = {}
        products = {}
        # Process forward direction edges
        for u, v, attrs in G.edges(data=True):
            if attrs.get('direction') == 'forward':
                if v == rxn_label and G.nodes[u]['bipartite'] == 'species':
                    reactants[u] = attrs.get('stoich_coeff', 1)
                elif u == rxn_label and G.nodes[v]['bipartite'] == 'species':
                    # Use stoich_coeff from corresponding species -> reaction edge if available
                    stoich_coeff = G.edges[v, rxn_label].get('stoich_coeff', 1) if (v, rxn_label) in G.edges else 1
                    products[v] = stoich_coeff
        rxn['reactants'] = dict(sorted(reactants.items()))
        rxn['products'] = dict(sorted(products.items()))
        reaction_list.append(rxn)
    return reaction_list


