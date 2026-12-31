import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression
import matplotlib.pyplot as plt
import matplotlib as mpl

# Show all columns (no matter how many)
pd.set_option('display.max_columns', None)

# Show all rows (be careful if the DF is huge)
pd.set_option('display.max_rows', None)

# Prevent long text inside cells from being cut off
pd.set_option('display.max_colwidth', None)

# Increase width of the output display to prevent wrapping
pd.set_option('display.width', 1000)

mpl.rcParams["axes.spines.right"] = False
mpl.rcParams["axes.spines.top"] = False

new_fontsize = 16  # Choose your desired font size in points
plt.rcParams['font.size'] = new_fontsize

def combine_dfs(stats_csv, stats34_csv):

    # Load the CSVs (only required columns)
    cols = ['filebase', 'n_crns_total', 'n_crns_valid', 'n_switchable', 'n_high_yield_sw']
    try:
        df1 = pd.read_csv(stats_csv, usecols=cols)
        df2 = pd.read_csv(stats34_csv, usecols=cols)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    # Combine CSVs: 
    # pd.concat stacks them, .groupby('filebase').sum() adds the values for matches
    combined_csvs = pd.concat([df1, df2]).groupby('filebase').sum().reset_index()
    combined_csvs = combined_csvs[combined_csvs['n_crns_valid'] > 0]
    combined_csvs['frac_switchable'] = combined_csvs['n_switchable'] / combined_csvs['n_crns_valid']
    combined_csvs['frac_high_yield_sw'] = combined_csvs['n_high_yield_sw'] / combined_csvs['n_crns_valid']
    return combined_csvs


# df3 = combine_dfs('conc3r_stats.csv', 'conc3r34_stats.csv')
# df2 = combine_dfs('conc2r_stats.csv', 'conc2r34_stats.csv')

df3 = combine_dfs('conc3r_no_dead_stats.csv', 'conc3r34_no_dead_stats.csv')
df2 = combine_dfs('conc2r_no_dead_stats.csv', 'conc2r34_no_dead_stats.csv')

df1 = combine_dfs('conc1r_stats.csv', 'conc1r34_stats.csv')


# result_column = 'frac_switchable'
result_column = 'frac_high_yield_sw'

result_label = "Fraction of switchable networks"

print("df3", len(df3))
print("df2", len(df2))
print("df1", len(df1))
print()

df3 = df3[df3[result_column] > 0]
df2 = df2[df2[result_column] > 0]
df1 = df1[df1[result_column] > 0]

print("Switchable")
print("df3", len(df3))
print("df2", len(df2))
print("df1", len(df1))
print()


graph_file_3 = 'conc3r_a_graph_props.csv'
graph_file_2 = 'conc2r_a_graph_props.csv'
graph_file_1 = 'conc1r_a_graph_props.csv'

df_graph_3  = pd.read_csv(graph_file_3)
df_graph_2  = pd.read_csv(graph_file_2)
df_graph_1  = pd.read_csv(graph_file_1)

print("Graphs")
print("df_graph_3", len(df_graph_3))
print("df_graph_2", len(df_graph_2))
print("df_graph_1", len(df_graph_1))
print()

left_on = 'filebase'
right_on = 'basename'
combined_df_3 = pd.merge(df3, df_graph_3, how='inner', left_on=left_on, right_on=right_on)
combined_df_2 = pd.merge(df2, df_graph_2, how='inner', left_on=left_on, right_on=right_on)
combined_df_1 = pd.merge(df1, df_graph_1, how='inner', left_on=left_on, right_on=right_on)
print("Combined")
print("combined_df_3", len(combined_df_3))
print("combined_df_2", len(combined_df_2))
print("combined_df_1", len(combined_df_1))
print()


print(combined_df_3.columns.tolist())

feature_cols = ['n_species', 
                'n_reactions', 
                'rxn_species_ratio', 
                'edge_density', 
                'global_efficiency', 
                'diameter', 
                'radius', 
                'harmonic_diameter', 
                'avg_shortest_path', 
                'algebraic_connectivity', 
                'laplacian_lambda_max', 
                'laplacian_lambda_std', 
                'adjacency_spectral_radius', 
                'adjacency_spectral_std', 
                'n_bridges', 
                'species_degree_mean', 
                'species_degree_std', 
                'species_degree_max', 
                'reaction_degree_mean', 
                'reaction_degree_max', 
                'betweenness_mean_all', 
                'betweenness_mean_species', 
                'betweenness_std_species', 
                'closeness_mean_species', 
                'closeness_std_species', 
                'eccentricity_mean_species', 
                'eccentricity_std_species', 
                'pagerank_mean_species', 
                'pagerank_std_species', 
                'species_proj_density', 
                'species_proj_avg_clustering', 
                'mean_path_reactant_to_nonreactant', 
                'max_path_reactant_to_nonreactant', 
                'reactant_betweenness_mean', 
                'reactant_closeness_mean', 
                'reactant_pagerank_mean', 
                'reactant_eccentricity_mean', 
                'reactant_constraint_mean', 
                'reactant_effective_size_mean', 
                'max_flow_reactants_to_nonreactants']
target_cols = [result_column]



feature_labels = ["Number of substances", 
                  "Number of reactions", 
                  "Ratio of reaction nodes to substance nodes", 
                  "Edge density", 
                  "Global efficiency", 
                  "Graph diameter", 
                  "Graph radius", 
                  "Harmonic diameter", 
                  "Average shortest path", 
                  "Algebraic connectivity", 
                  "Largest Laplacian eigenvalue", 
                  "Spread of the Laplacian eigenvalue distribution", 
                  "Adjacency spectral radius", 
                  "Standard deviation of the real parts of the adjacency eigenvalues", 
                  "Number of bridges", 
                  "Mean degree of substances", 
                  "Standard deviation of substances' degrees", 
                  "Maximal degree of substances", 
                  "Mean degree of reactions", 
                  "Maximal degree of reactions", 
                  "Mean betweenness centrality over all nodes (reactions and substances)", 
                  "Mean betweenness centrality over substance nodes", 
                  "Standard deviation of betweenness centralities over substance nodes", 
                  "Mean closeness centrality from each substance to all other nodes", 
                  "Standard deviation of closeness centrality at each substance", 
                  "Mean eccentricity over substance nodes", 
                  "Standard deviation of eccentricities over substance nodes", 
                  "Mean pagerank over substance nodes", 
                  "Standard deviation of pageranks over substance nodes", 
                  "Density of substance-substance projections", 
                  "Mean local clustering coefficient of substance-substance projections", 
                  "Mean path length between substrate and non-substrate", 
                  "Maximal path length between substrate and non-substrate", 
                  "Mean betweenness centralities among substrates", 
                  "Mean closeness centrality among substrates", 
                  "Mean pagerank among substrates", 
                  "Mean eccentricity among substrates", 
                  "Burt's structural constraint among substrates", 
                  "Mean non-redundant contacts in each substrate's neighbourhood", 
                  "Maximal flow from substrates to non-substrates"]


feature_dict = dict(zip(feature_cols, feature_labels))


def print_correlations(df):
    for feature in feature_cols:
        for target in target_cols:
            print(f"{feature}\t{target}\t{df[feature].corr(df[target]):.2f}, {mutual_info_regression(df[[feature]], df[target])[0]:.2f}")

# print("combined_df_3")
# print_correlations(combined_df_3)
# print("combined_df_2")
# print_correlations(combined_df_2)
# print("combined_df_1")
# print_correlations(combined_df_1)


def print_correlations_all(df3r,df2r,df1r):
    for feature in feature_cols:
        for target in target_cols:
            print(f"{feature_dict[feature]},",
                f"{df3r[feature].corr(df3r[target]):.2f},{mutual_info_regression(df3r[[feature]], df3r[target])[0]:.2f},",
                f"{df2r[feature].corr(df2r[target]):.2f},{mutual_info_regression(df2r[[feature]], df2r[target])[0]:.2f},"
                f"{df1r[feature].corr(df1r[target]):.2f},{mutual_info_regression(df1r[[feature]], df1r[target])[0]:.2f}")
print_correlations_all(combined_df_3,combined_df_2,combined_df_1)

bins = 50
cmap = 'Blues'

outdirs = ['graph_stat3', 'graph_stat2', 'graph_stat1']
combined_dfs = [combined_df_3, combined_df_2, combined_df_1]
for outdir, df in zip(outdirs, combined_dfs):
    for feature in feature_cols:
        plt.figure(figsize=(10, 6))
        # plt.scatter(df[feature], df[result_column], alpha=0.5)
        plt.hist2d(df[feature], df[result_column], bins=bins, cmap=cmap, density=True, cmin=1)
        plt.xlabel(feature_dict[feature])
        plt.ylabel(result_label)
        plt.ylim(0, 0.7)
        outname = outdir + '/' + feature +'.png'
        plt.savefig(outname, dpi=300, bbox_inches="tight")
        plt.close()
