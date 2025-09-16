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
    - formats: Variable number of format strings (e.g., 'gml', 'graphml', 'json', 'pkl')
    - base_filename: Base name for output files (without extension)
    """
    # Supported formats
    valid_formats = {'gml', 'graphml', 'json', 'pkl'}
    
    # Validate input formats
    formats = [f.lower() for f in formats]
    invalid_formats = set(formats) - valid_formats
    if invalid_formats:
        raise ValueError(f"Invalid formats: {invalid_formats}. Supported formats: {valid_formats}")
    
    # Convert base_filename to string and normalize path
    base_filename = os.path.normpath(str(base_filename))
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(base_filename) or '.', exist_ok=True)
    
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
        output_file = f"{base_filename}.{fmt}"
        try:
            if fmt == 'gml':
                nx.write_gml(H, output_file)
            elif fmt == 'graphml':
                nx.write_graphml(H, output_file)
            elif fmt == 'json':
                data = json_graph.node_link_data(H, edges="edges")
                with open(output_file, "w") as f:
                    json.dump(data, f, indent=2)
            elif fmt == 'pkl':
                with open(output_file, "wb") as f:
                    pickle.dump(graph, f)
                    f.flush()  # Ensure file is written
                # Verify file was created
                if not os.path.exists(output_file):
                    raise IOError(f"Pickle file {output_file} was not created")
        except Exception as e:
            raise IOError(f"Failed to save graph in {fmt} format to {output_file}: {str(e)}")

def conc_csv(sol, species, csvfile):
    """
    Save concentration vs. time arrays to a csv file
    
    Parameters:
    - sol: solution object from solve_ivp
    - species: list of species names
    - csvfile: csv file where to save concentrations and time
    """
    if not species:
        raise ValueError("Species list cannot be empty")
    if not hasattr(sol, 't') or not hasattr(sol, 'y'):
        raise ValueError("Solution object must have 't' and 'y' attributes")
    if len(species) != sol.y.shape[0]:
        raise ValueError(f"Number of species ({len(species)}) does not match solution dimensions ({sol.y.shape[0]})")
    if len(sol.t) != sol.y.shape[1]:
        raise ValueError("Number of time points does not match solution array length")
    
    # Convert csvfile to string and normalize path
    csvfile = os.path.normpath(str(csvfile))
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(csvfile) or '.', exist_ok=True)
    
    try:
        data = np.column_stack((sol.t, sol.y.T))
        header = 'time,' + ','.join(f'{sp}' for sp in species)
        np.savetxt(csvfile, data, delimiter=',', header=header, fmt='%.6f')
    except (OSError, PermissionError) as e:
        raise IOError(f"Failed to save CSV file: {str(e)}")