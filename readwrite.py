import networkx as nx
import numpy as np 
import json
from networkx.readwrite import json_graph
import pickle
import os

def save_network(graph, base_filename, *formats):
    """
    Save a NetworkX graph in multiple formats, handling np.int8 attributes.
    
    Parameters:
    - graph: NetworkX graph object to save
    - formats: Variable number of format strings (e.g., 'gml', 'graphml', 'json', 'pickle')
    - base_filename: Base name for output files (without extension)
    """
    # Supported formats
    valid_formats = {'gml', 'graphml', 'json', 'pickle'}
    
    # Validate input formats
    formats = [f.lower() for f in formats]
    invalid_formats = set(formats) - valid_formats
    if invalid_formats:
        raise ValueError(f"Invalid formats: {invalid_formats}. Supported formats: {valid_formats}")
    
    # Create a copy of the graph to modify attributes
    H = graph.copy()
    
    # Convert np.int8 attributes to standard Python int
    for node in H.nodes():
        for key, value in H.nodes[node].items():
            if isinstance(value, np.integer):
                H.nodes[node][key] = int(value)
    for u, v in H.edges():
        for key, value in H[u][v].items():
            if isinstance(value, np.integer):
                H[u][v][key] = int(value)
    
    # Save in each specified format
    for fmt in formats:
        if fmt == 'gml':
            nx.write_gml(H, f"{base_filename}.gml")
        elif fmt == 'graphml':
            nx.write_graphml(H, f"{base_filename}.graphml")
        elif fmt == 'json':
            data = json_graph.node_link_data(H, edges="edges")  # Explicitly set edges="edges"
            with open(f"{base_filename}.json", "w") as f:
                json.dump(data, f, indent=2)
        elif fmt == 'pickle':
            with open(f"{base_filename}.pkl", "wb") as f:
                pickle.dump(graph, f)  # Pickle can handle np.int8, so use original graph


def conc_csv(sol, species, csvfile):
    """
    Save concentration vs. time arrays to a csv file
    
    Parameters:
    - sol: solution object from solve_ivp
    - species: list of species names
    - csvfile: csv file where to save concentrations and time
    """

    data = np.column_stack((sol.t, sol.y.T))
    header = 'time,' + ','.join(f'{sp}' for sp in species)
    np.savetxt(csvfile, data, delimiter=',', header=header, fmt='%.6f')