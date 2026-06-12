import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

in_csv = 'graphs_hysw2r34min4.csv'
gmldir = r"C:/sumerian/netsmp/valid_nets34"
out_dir = 'graphs_hysw2r34min4pic'

df = pd.read_csv(in_csv)


def save_reaction_graph(G, r_str, filepath):
    """
    Draws a bipartite graph with reactions as squares aligned horizontally and species as circles
    positioned to minimize edge lengths. Edge labels show stoichiometric coefficients.

    Parameters:
    - G: NetworkX Graph object
    """

    species = set(n for n, d in G.nodes(data=True) if d['bipartite'] == 'species')
    reactions = set(n for n, d in G.nodes(data=True) if d['bipartite'] == 'reactions')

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

    plt.title(f"Reaction network: {len(species)} Species (circles) and {len(reactions)} Reactions (squares)\n{r_str}")
    plt.axis('off')
    plt.savefig(filepath)
    plt.close()







for filebase, r_str in zip(df['filebase'], df['str']):
    G = nx.read_gml(gmldir+"/"+filebase+".gml")

    filepath = out_dir+"/"+filebase+".png"

    print(filebase, r_str)
    save_reaction_graph(G, r_str.replace("|","\n").lower(), filepath)