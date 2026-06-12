import pandas as pd
import os 
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np 
import re 

in1_34 = 'graphs_hysw1r34.csv'
in2_34 = 'graphs_hysw2r34.csv'

dir1_34  = 'graphs_hysw1r34pic'
dir2_34 = 'graphs_hysw2r34pic'

ins = [in1_34, in2_34]
dirs = [dir1_34, dir2_34]

base_path = "../"

def natural_sort_key(s):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', str(s))]

def subscript_text(text):
    """Convert common labels to nice LaTeX with capital S and subscript numbers"""
    text = str(text)
    
    # Rule 1: s1, S1, s10, S10, s123 → $S_{1}$, $S_{10}$, $S_{123}$
    text = re.sub(r'\b[sS](\d+)\b', lambda m: f'$S_{{{m.group(1)}}}$', text)
    
    # Rule 2: Any letter immediately followed by digits → subscript the digits
    #     (e.g. v1 → v₁, H2O → H₂O, T12 → T₁₂)
    text = re.sub(r'([A-Za-z])([0-9]+)', r'\1$_{\2}$', text)
    
    return text

def draw_reaction_graph(G, outpath,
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
    plt.savefig(outpath)
    plt.close()


for i, o in zip(ins, dirs):
    df = pd.read_csv(i)
    for index, row in df.iterrows():
        G = nx.read_gml(base_path+"/valid_nets34/"+row['filebase']+".gml")
        outpath = o + "/" + row['filebase'] + ".png"
        draw_reaction_graph(G, outpath)
