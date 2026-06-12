import os
import networkx as nx
import numpy as np


def load_file_list(txt_filepath):
    file_list = []
    with open(txt_filepath, 'r', encoding='utf-8') as f:
        for line in f:
            clean_name = line.strip()
            if clean_name:  # Skip empty lines
                file_list.append(f"{clean_name}.gml")
    return file_list

def collect_degrees(directories, file_list):
    species_degs = []
    reaction_degs = []
    
    for filename in file_list:
        if not filename.endswith('.gml'):
            continue
            
        filepath = None
        # Search for the file in the provided directories
        for directory in directories:
            target_path = os.path.join(directory, filename)
            if os.path.exists(target_path):
                filepath = target_path
                break  # Stop searching once found
                
        if filepath is None:
            print(f"File not found in any directory: {filename}")
            continue

        try:
            G = nx.read_gml(filepath, destringizer=str)
        except Exception as e:
            print(f"Could not read {filename}: {e}")
            continue

        species   = [n for n, d in G.nodes(data=True) if d.get("bipartite") == 'species']
        reactions = [n for n, d in G.nodes(data=True) if d.get("bipartite") == 'reactions']

        species_degs.extend([G.degree(n) for n in species])
        reaction_degs.extend([G.degree(n) for n in reactions])
        
    return np.array(species_degs), np.array(reaction_degs)

def discrete_histogram(data, support):
    """
    Compute a normalized histogram over a fixed integer support.

    data    : 1D array-like of integers
    support : 1D array-like of integers (allowed values)

    Returns
    -------
    hist : np.ndarray
        Probability mass for each value in `support`
        Same length as `support`
    """
    data = np.asarray(data, dtype=int)
    support = np.asarray(support, dtype=int)

    counts = np.zeros(len(support), dtype=int)
    for i, v in enumerate(support):
        counts[i] = np.sum(data == v)

    total = counts.sum()
    if total == 0:
        return counts.astype(float)
    return counts / total


def print_stats(name, s_deg, r_deg):
    if len(s_deg):
        print(f"{name} – Species degree   min: {s_deg.min()}, max: {s_deg.max()}")
    else:
        print(f"{name} – No species")
    if len(r_deg):
        print(f"{name} – Reaction degree  min: {r_deg.min()}, max: {r_deg.max()}")
    else:
        print(f"{name} – No reactions")


# ==================================================================================

txt_file_list = 'olafcsv/processed_subset_filebases.txt'

subset_files = load_file_list(txt_file_list)

print('Number of processed files:', len(subset_files))

directories_sub = ['valid_nets', 'valid_nets34']

sub_species,  sub_reactions    = collect_degrees(directories_sub, subset_files)
print('Done collect_degrees for processed files')

print_stats("Subset", sub_species, sub_reactions)


species_support   = np.arange(1, 12)   # 1..11
reactions_support = np.arange(2, 7)    # 2..6

sub_species_hist  = discrete_histogram(sub_species,  species_support)
sub_react_hist  = discrete_histogram(sub_reactions,  reactions_support)

np.savez(
    "species_reactions_histograms_20260514.npz",
    species_support=species_support,
    reactions_support=reactions_support,
    sub_species_hist=sub_species_hist,
    sub_react_hist=sub_react_hist
)