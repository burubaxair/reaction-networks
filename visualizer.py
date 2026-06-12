import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from networkx.algorithms import bipartite

import matplotlib.pyplot as plt
import numpy as np

def plot_conc_time(sol, species, show=True, filename=None):
    """
    Plot concentration vs time for each species.

    Parameters:
    - sol: object with attributes t (1D array) and y (2D array, species x time)
    - species: list of species names
    - show: bool, whether to display the plot
    - filename: str, optional file path to save the plot
    """
    # Validate inputs
    if not hasattr(sol, 't') or not hasattr(sol, 'y'):
        raise AttributeError("Solution object must have 't' and 'y' attributes")
    
    plt.figure()
    for i, sp in enumerate(species):
        plt.plot(sol.t, sol.y[i], label=sp)
    
    plt.xlabel('Time')
    plt.ylabel('Concentration')
    plt.legend()
    plt.grid(True)
    
    if filename:
        plt.savefig(filename)
    
    if show:
        plt.show()
    
    plt.close()

# ======================================================================================================

# def draw_reaction_graph(G):
#     """
#     Draws a bipartite graph with reactions as squares aligned horizontally and species as circles
#     positioned to minimize edge lengths. Edge labels show stoichiometric coefficients.
    
#     Parameters:
#     - G: NetworkX Graph object
#     """

#     species = set(n for n, d in G.nodes(data=True) if d['bipartite'] == 'species')
#     reactions = set(n for n, d in G.nodes(data=True) if d['bipartite'] == 'reactions')
    
#     if not reactions:
#         raise ValueError("No reactions")

#     # Initial positions: reactions horizontally uniform at y=0
#     pos = {}
#     if len(reactions) > 0:
#         x_vals = np.linspace(0, 1, len(reactions))
#         for i, r in enumerate(reactions):
#             pos[r] = (x_vals[i], 0)
    
#     # Use spring layout to position species, fixing reactions
#     pos = nx.spring_layout(G, pos=pos, fixed=reactions if len(reactions) > 0 else None,
#                            k=1.0 / np.sqrt(G.number_of_nodes() + 1), iterations=500)
    
#     # Plot the graph
#     plt.figure(figsize=(12, 8))
#     # Draw species as circles
#     nx.draw_networkx_nodes(G, pos, nodelist=species, node_shape='o', node_color='lightblue', node_size=600)
#     # Draw reactions as squares
#     nx.draw_networkx_nodes(G, pos, nodelist=reactions, node_shape='s', node_color='lightgreen', node_size=600)
#     # Draw edges
#     nx.draw_networkx_edges(G, pos, edge_color='gray')
#     # Draw node labels
#     nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
#     # Draw edge labels (stoichiometric coefficients)
#     edge_labels = nx.get_edge_attributes(G, 'stoich_coeff')
#     nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
    
#     plt.title(f"Reaction network: {len(species)} Species (circles) and {len(reactions)} Reactions (squares)")
#     plt.axis('off')
#     plt.show()

# =============================================================================================================


import re

# def subscript_text(text):
#     """Turn numbers into subscripts: H2O → H₂O, v1 → v₁"""
#     return re.sub(r'(\d+)', r'$_{\1}$', str(text))

def subscript_text(text):
    """Convert common labels to nice LaTeX with capital S and subscript numbers"""
    text = str(text)
    
    # Rule 1: s1, S1, s10, S10, s123 → $S_{1}$, $S_{10}$, $S_{123}$
    text = re.sub(r'\b[sS](\d+)\b', lambda m: f'$S_{{{m.group(1)}}}$', text)
    
    # Rule 2: Any letter immediately followed by digits → subscript the digits
    #     (e.g. v1 → v₁, H2O → H₂O, T12 → T₁₂)
    text = re.sub(r'([A-Za-z])([0-9]+)', r'\1$_{\2}$', text)
    
    return text

def natural_sort_key(s):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', str(s))]

def draw_reaction_graph(G,
                        species_labels=None,
                        reactants=None,
                        products=None,
                        title=None,
                        figsize=(14, 9),
                        node_size=800,
                        k_spring=1.5,
                        seed=42):

    """
    Draw a bipartite reaction network with customizable species coloring and labels.
    
    Parameters:
    -----------
    G : networkx.Graph
        Bipartite graph with 'bipartite' attribute: 'species' or 'reactions'
    species_labels : dict, optional
        {species_node: "Custom Label"} – overrides default node names for species only
    reactants : list or set, optional
        Species nodes that should be colored orange (tab:orange)
    products : list or set, optional
        Species nodes that should be colored green (tab:green)
    title : str, optional
        Custom title (default: auto-generated)
    figsize, node_size, k_spring, seed : customization options
    """

    species = [n for n, d in G.nodes(data=True) if d.get('bipartite') == 'species']
    reactions = [n for n, d in G.nodes(data=True) if d.get('bipartite') == 'reactions']

    if not reactions:
        raise ValueError("No reactions")
    if not species:
        raise ValueError("No species")

    # Convert reactants/products to sets for fast lookup
    reactants = set(reactants) if reactants is not None else set()
    products = set(products) if products is not None else set()

    # Validate that provided reactants/products are actually species
    invalid_reactants = reactants - set(species)
    invalid_products = products - set(species)
    if invalid_reactants:
        raise ValueError(f"These are not species nodes: {invalid_reactants}")
    if invalid_products:
        raise ValueError(f"These are not species nodes: {invalid_products}")

    # Reactions fixed horizontally
    pos = {}
    x_vals = np.linspace(0, 1, len(reactions))
    sorted_reactions = sorted(reactions, key=natural_sort_key)
    for i, r in enumerate(sorted_reactions):
        pos[r] = (x_vals[i], 0)

    # Spring layout with reactions fixed
    pos = nx.spring_layout(G, pos=pos, fixed=reactions,
                           k=k_spring/np.sqrt(len(species)+1),
                           iterations=1000,
                           seed=seed)

    # === Node colors for species ===
    species_colors = []
    for node in species:
        if node in reactants:
            species_colors.append('tab:orange')
        elif node in products:
            species_colors.append('tab:green')
        else:
            species_colors.append('white')


    plt.figure(figsize=figsize)

    # Species → white circles with thick black border
    nx.draw_networkx_nodes(G, pos, nodelist=species,
                           node_shape='o',
                           node_color=species_colors,
                           edgecolors='black',
                           linewidths=1.5,
                           node_size=node_size)

    # Reactions → white rhombuses (diamonds) with thick border
    nx.draw_networkx_nodes(G, pos, nodelist=reactions,
                           node_shape='D',           
                           node_color='white',
                           edgecolors='black',
                           linewidths=1.5,
                           node_size=node_size)

    # Edges
    nx.draw_networkx_edges(G, pos, width=3, edge_color='#C0C0C0', alpha=0.8)

    # Node labels
    labels = {node: subscript_text(node) for node in G.nodes()}
    # Override species labels if provided
    if species_labels is not None:
        if not isinstance(species_labels, dict):
            raise TypeError("species_labels must be a dictionary {node: label}")
        labels.update({k: v for k, v in species_labels.items() if k in species})    
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=12, font_family='Arial', font_weight='normal')

    # Stoichiometric coefficients
    edge_labels_raw = nx.get_edge_attributes(G, 'stoich_coeff')
    edge_labels = {}
    for (u, v), coeff in edge_labels_raw.items():
        edge_labels[(u, v)] = str(coeff)
            

    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, 
                                         font_size=12, font_color='black', font_family='Arial', font_weight='normal',
                                         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.6, linewidth=0))
    if title is None:
        title = (f"Reaction network: {len(species)} Species (circles) and {len(reactions)} Reactions (squares)")

    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

# =============================================================================================================

def print_graph(graph):
    """
    Print a NetworkX bipartite graph with node sets 'reactions' and 'species'.
    
    Parameters:
    - raph: nx.Graph, the NetworkX bipartite graph.
    """
    
    # Handle empty graph case
    if graph.number_of_nodes() == 0:
        print("Error: Could not determine bipartite node sets: Graph is empty")
        return
    
    # Check if the graph is bipartite
    if not bipartite.is_bipartite(graph):
        print("Warning: This graph is not bipartite!")
        return
    
    # Print graph-level attributes
    if graph.graph:
        print("Graph Attributes:")
        for attr, value in graph.graph.items():
            print(f"  {attr}: {value}")
    else:
        print("Graph Attributes: None")
    
    # Collect bipartite sets directly from node attributes if present (handles disconnected graphs)
    reactions_set = None
    species_set = None
    has_bipartite_attr = any('bipartite' in d for n, d in graph.nodes(data=True))
    if has_bipartite_attr:
        reactions_set = set()
        species_set = set()
        for n, d in graph.nodes(data=True):
            bip = d.get('bipartite')
            if isinstance(bip, (int, str)):
                bip_lower = bip.lower() if isinstance(bip, str) else bip
                if bip_lower == 0 or bip_lower == 'reactions':
                    reactions_set.add(n)
                elif bip_lower == 1 or bip_lower == 'species':
                    species_set.add(n)
        # Only use if complete (non-empty sets); otherwise fallback
        if not (reactions_set and species_set):
            has_bipartite_attr = False

    if not has_bipartite_attr:
        # Fallback to bipartite.sets
        try:
            set1, set2 = bipartite.sets(graph)
            # Determine which set is "reactions" and which is "species"
            sample_node = next(iter(graph.nodes(data=True)))[1]
            if 'bipartite' in sample_node:
                # Assume bipartite=0 is reactions, bipartite=1 is species
                reactions_set = set1 if any(graph.nodes[n].get('bipartite') == 0 for n in set1) else set2
                species_set = set2 if reactions_set == set1 else set1
            else:
                # If no bipartite attribute, check for 'type' or 'role' attributes
                reactions_set = set1
                species_set = set2
                for node, attrs in graph.nodes(data=True):
                    node_type = attrs.get('type', attrs.get('role', ''))
                    if node_type.lower() == 'reactions' and node in species_set:
                        reactions_set, species_set = species_set, set1
                        break
                    elif node_type.lower() == 'species' and node in reactions_set:
                        reactions_set, species_set = species_set, set1
                        break
        except (nx.NetworkXError, nx.NetworkXPointlessConcept) as e:
            print(f"Error: Could not determine bipartite node sets: {e}")
            return
    
    print("\n=== Bipartite Node Sets ===")
    print(f"reactions: {sorted(reactions_set)}")
    print(f"species: {sorted(species_set)}")
    
    sorted_edges = []
    for source, target, attrs in graph.edges(data=True):
        # Determine which node is the reaction (in reactions_set)
        reaction = source if source in reactions_set else target
        species = target if source in reactions_set else source
        # Get edge attribute values as a string for sorting
        values_str = ", ".join(str(v) for v in attrs.values()) if attrs else ""
        sorted_edges.append((reaction, species, values_str, source, target, attrs))
    
    # Sort edges: first by reaction name, then by edge attribute values
    sorted_edges.sort(key=lambda x: (x[0], x[2]))
    
    # Print sorted edges
    print("\n=== Edges ===")
    for _, _, _, source, target, attrs in sorted_edges:
        if attrs:
            values_str = ", ".join(str(v) for v in attrs.values())
            print(f"({source}, {target}): {values_str}")
        else:
            print(f"({source}, {target}): No attributes")