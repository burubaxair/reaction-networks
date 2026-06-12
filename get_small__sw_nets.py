import pandas as pd
import os 
import networkx as nx

# in1_34 = 'hysw1r34.csv'
# in2_34 = 'hysw2r34.csv'

# out1_34 = 'graphs_hysw1r34.csv'
# out2_34 = 'graphs_hysw2r34.csv'

# ins = [in1_34, in2_34]
# outs = [out1_34, out2_34]

# in2_34 = 'hysw2r34min4.csv'
# out2_34 = 'graphs_hysw2r34min4.csv'

# ins = [in2_34]
# outs = [out2_34]

# in2 = 'hysw2rs6r2.csv'
# out2 = 'graphs_hysw2rs6r2.csv'

# ins = [in2]
# outs = [out2]

# in1 = 'hysw1r34min3.csv'
# out1 = 'graphs_hysw1r34min3.csv'

# ins = [in1]
# outs = [out1]

in1 = 'hysw1r.csv'                                                                                                                                                                     
in2 = 'hysw2r.csv'                                                                                                                                                                     
in3 = 'hysw3r.csv'

out1 = 'graphs_hysw1r.csv'                                                                                                                                                                  
out2 = 'graphs_hysw2r.csv'                                                                                                                                                             
out3 = 'graphs_hysw3r.csv'

ins  = [in2]
outs = [out2]



base_path = "../"

def get_gml(filepath):
	directory, filename = os.path.split(filepath)
	return filename


def gml_to_reaction_strings(gml_path):
    """
    Read a GML bipartite reaction network and return a string representation
    of all reactions, assuming all are reversible (written with <=>).

    Convention
    ----------
    Stoichiometric coefficient sign:
        negative -> species is on the LEFT side (reactant in forward direction)
        positive -> species is on the RIGHT side (product in forward direction)

    A species with coefficient -2 appears as "2 Sx" on the left.
    A species with coefficient +1 appears as "Sx" on the right (no prefix).
    A species with coefficient +2 appears as "2 Sx" on the right.

    The reactions are joined by " | ".

    Parameters
    ----------
    gml_path : str
        Path to the .gml file.

    Returns
    -------
    str
        E.g. "S8 <=> S9 + 2 S7 | 2 S9 + S8 <=> 2 S1 + S7"
    """
    G = nx.read_gml(gml_path)

    # Build lookup: node label -> bipartite type
    # and reaction label -> {species_label: stoich_coeff}
    reactions = {}   # {reaction_label: {species_label: coeff}}

    for n, d in G.nodes(data=True):
        if d.get('bipartite') == 'reactions':
            reactions[n] = {}

    for u, v, d in G.edges(data=True):
        coeff = d.get('stoich_coeff', d.get('weight', 1))
        u_type = G.nodes[u].get('bipartite')
        v_type = G.nodes[v].get('bipartite')

        if u_type == 'species' and v_type == 'reactions':
            species_label  = u.upper()   # e.g. 's1' -> 'S1'
            reaction_label = v
        elif u_type == 'reactions' and v_type == 'species':
            species_label  = v.upper()
            reaction_label = u
        else:
            continue

        reactions[reaction_label][species_label] = int(coeff)

    def format_side(species_coeff_pairs):
        """
        Format one side of a reaction from a list of (species, abs_coeff) pairs.
        Returns e.g. "2 S1 + S7"
        """
        terms = []
        for sp, abs_coeff in sorted(species_coeff_pairs):  # sort for determinism
            if abs_coeff == 1:
                terms.append(sp)
            else:
                terms.append(f"{abs_coeff} {sp}")
        return ' + '.join(terms)

    reaction_strings = []
    for r_label in sorted(reactions):
        stoich = reactions[r_label]

        left_terms  = [(sp, abs(c)) for sp, c in stoich.items() if c < 0]
        right_terms = [(sp, abs(c)) for sp, c in stoich.items() if c > 0]

        left_str  = format_side(left_terms)
        right_str = format_side(right_terms)

        reaction_strings.append(f"{left_str} <=> {right_str}")

    return ' | '.join(reaction_strings)

for i, o in zip(ins, outs):
	df = pd.read_csv(i)
	unique_df = df.drop_duplicates(subset=['filebase', 'n_species', 'n_reactions', 'gml_file'])
	unique_df['gml_file'] = df['gml_file'].apply(get_gml)
	unique_df['str'] = (base_path+df['gml_file']).apply(gml_to_reaction_strings)
	unique_df[['filebase', 'n_species', 'n_reactions', 'gml_file', 'str']].to_csv(o)