import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import sys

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

print(df3.columns.tolist(),'\n')


graph_file_3 = 'conc3r_a_elementary_graph_composition.csv'
graph_file_2 = 'conc2r_a_elementary_graph_composition.csv'
graph_file_1 = 'conc1r_a_elementary_graph_composition.csv'

df_graph_3  = pd.read_csv(graph_file_3)
df_graph_2  = pd.read_csv(graph_file_2)
df_graph_1  = pd.read_csv(graph_file_1)

print("Graphs")
print("df_graph_3", len(df_graph_3))
print("df_graph_2", len(df_graph_2))
print("df_graph_1", len(df_graph_1))
print()

print(df_graph_3.columns.tolist(),'\n')


# sys.exit()

left_on = 'filebase'
right_on = 'filebase'
combined_df_3 = pd.merge(df3, df_graph_3, how='inner', left_on=left_on, right_on=right_on)
combined_df_2 = pd.merge(df2, df_graph_2, how='inner', left_on=left_on, right_on=right_on)
combined_df_1 = pd.merge(df1, df_graph_1, how='inner', left_on=left_on, right_on=right_on)
print("Combined")
print("combined_df_3", len(combined_df_3))
print("combined_df_2", len(combined_df_2))
print("combined_df_1", len(combined_df_1))
print()


print(combined_df_3.columns.tolist())



feature_cols = ['n_types_present',
                'n_nonunit_rxns',
                'n_dnu_zero_rxns', 
                'sum_abs_dnu', 
                'n_coef_abs2', 
                'mean_abs_nu',
                'n_dnu_abs1', 'n_dnu_abs2plus',
                'n_rxn_shape_1_1','n_rxn_shape_1_2','n_rxn_shape_1_3','n_rxn_shape_2_2','n_rxn_shape_2_3','n_rxn_shape_3_3',
                'mean_rxn_order',
                'n_rxn_order_ge3',
                'type_entropy',
                'n_species_deg1','n_species_deg2','n_species_deg3plus',
                'n_species_nu2',
                'n_species_mixed_nu',
                'sum_nu_spread',
                'rxn_coupling_density', 'mean_rxn_neighbours',
                'stoich_rank','n_conservation_laws',
                'n_complexes','n_linkage_classes',
                'stoich_density', 'stoich_log10_cond',
                'sub_n_rxn_touched','sub_n_rxn_active0',
                'sub_n_coef_abs2plus','sub_mean_abs_nu','sub_n_mixed_nu','sub_mean_degree','sub_min_degree','sub_max_degree',
              ]

#_pr : per number of reactions


# for df in [combined_df_3, combined_df_2, combined_df_1]:
#     df['n_types_present_pr'] = df['n_types_present'] / df['n_reactions']
#     df['n_nonunit_rxns_pr'] = df['n_nonunit_rxns'] / df['n_reactions']
#     df['n_dnu_zero_rxns_pr'] = df['n_dnu_zero_rxns'] / df['n_reactions']
#     df['sum_abs_dnu_pr'] = df['sum_abs_dnu'] / df['n_reactions']
#     df['n_coef_abs2_pr'] = df['n_coef_abs2'] / df['n_reactions']
#     df['n_dnu_abs1_pr'] = df['n_dnu_abs1'] / df['n_reactions']
#     df['n_dnu_abs2plus_pr'] = df['n_dnu_abs2plus'] / df['n_reactions']
#     df['n_rxn_shape_1_1_pr'] = df['n_rxn_shape_1_1'] / df['n_reactions']
#     df['n_rxn_shape_1_2_pr'] = df['n_rxn_shape_1_2'] / df['n_reactions']
#     df['n_rxn_shape_1_3_pr'] = df['n_rxn_shape_1_3'] / df['n_reactions']
#     df['n_rxn_shape_2_2_pr'] = df['n_rxn_shape_2_2'] / df['n_reactions']
#     df['n_rxn_shape_2_3_pr'] = df['n_rxn_shape_2_3'] / df['n_reactions']
#     df['n_rxn_shape_3_3_pr'] = df['n_rxn_shape_3_3'] / df['n_reactions']
#     df['n_rxn_order_ge3_pr'] = df['n_rxn_order_ge3'] / df['n_reactions']
#     df['type_entropy_pr'] = df['type_entropy'] / df['n_reactions']
#     df['n_species_deg1_pr'] = df['n_species_deg1'] / df['n_reactions']
#     df['n_species_deg2_pr'] = df['n_species_deg2'] / df['n_reactions']
#     df['n_species_deg3plus_pr'] = df['n_species_deg3plus'] / df['n_reactions']
#     df['n_species_nu2_pr'] = df['n_species_nu2'] / df['n_reactions']
#     df['n_species_mixed_nu_pr'] = df['n_species_mixed_nu'] / df['n_reactions']
#     df['sum_nu_spread_pr'] = df['sum_nu_spread'] / df['n_reactions']
#     df['rxn_coupling_density_pr'] = df['rxn_coupling_density'] / df['n_reactions']
#     df['mean_rxn_neighbours_pr'] = df['mean_rxn_neighbours'] / df['n_reactions']
#     df['stoich_rank_pr'] = df['stoich_rank'] / df['n_reactions']
#     df['n_conservation_laws_pr'] = df['n_conservation_laws'] / df['n_reactions']
#     df['n_complexes_pr'] = df['n_complexes'] / df['n_reactions']
#     df['n_linkage_classes_pr'] = df['n_linkage_classes'] / df['n_reactions']
#     df['sub_n_rxn_touched_pr'] = df['sub_n_rxn_touched'] / df['n_reactions']
#     df['sub_n_rxn_active0_pr'] = df['sub_n_rxn_active0'] / df['n_reactions']
#     df['sub_n_edges_pr'] = df['sub_n_edges'] / df['n_reactions']
#     df['sub_n_coef_abs1_pr'] = df['sub_n_coef_abs1'] / df['n_reactions']
#     df['sub_n_coef_abs2plus_pr'] = df['sub_n_coef_abs2plus'] / df['n_reactions']
#     df['sub_n_mixed_nu_pr'] = df['sub_n_mixed_nu'] / df['n_reactions']
#     df['sub_n_rxn_multi_pr'] = df['sub_n_rxn_multi'] / df['n_reactions']

# feature_cols_scaled = [
# 'n_types_present_pr',
# 'n_nonunit_rxns_pr',
# 'n_dnu_zero_rxns_pr',
# 'sum_abs_dnu_pr',
# 'n_coef_abs2_pr',
# 'n_dnu_abs1_pr',
# 'n_dnu_abs2plus_pr',
# 'n_rxn_shape_1_1_pr',
# 'n_rxn_shape_1_2_pr',
# 'n_rxn_shape_1_3_pr',
# 'n_rxn_shape_2_2_pr',
# 'n_rxn_shape_2_3_pr',
# 'n_rxn_shape_3_3_pr',
# 'n_rxn_order_ge3_pr',
# 'type_entropy_pr',
# 'n_species_deg1_pr',
# 'n_species_deg2_pr',
# 'n_species_deg3plus_pr',
# 'n_species_nu2_pr',
# 'n_species_mixed_nu_pr',
# 'sum_nu_spread_pr',
# 'rxn_coupling_density_pr',
# 'mean_rxn_neighbours_pr',
# 'stoich_rank_pr',
# 'n_conservation_laws_pr',
# 'n_complexes_pr',
# 'n_linkage_classes_pr',
# 'sub_n_rxn_touched_pr',
# 'sub_n_rxn_active0_pr',
# 'sub_n_edges_pr',
# 'sub_n_coef_abs1_pr',
# 'sub_n_coef_abs2plus_pr',
# 'sub_n_mixed_nu_pr',
# 'sub_n_rxn_multi_pr'
# ]

target_cols = [result_column]


#'deficiency','max_abs_dnu', 'max_abs_nu','max_rxn_order','n_coef_abs1','n_independent_cycles','n_rxns_in_cycles',
#'sub_act0_b','sub_act0_c','sub_act0_d','sub_act0_e','sub_act0_f','sub_act0_g','sub_act0_h','sub_act0_i','sub_act0_j','sub_act0_k','sub_act0_l','sub_act0_m','sub_act0_n','sub_act0_o','sub_act0_p',
#'sub_closure_n_species','sub_closure_n_rxn','sub_closure_depth',
#'sub_reach_b','sub_reach_c','sub_reach_d','sub_reach_e','sub_reach_f','sub_reach_g','sub_reach_h','sub_reach_i','sub_reach_j','sub_reach_k','sub_reach_l','sub_reach_m','sub_reach_n','sub_reach_o','sub_reach_p',
#'sum_abs_nu',


feature_labels = ['Number of distinct elementary reaction types', # 'Number of elementary reaction types',
                  'Reactions with non-unit stoichiometry', #r'Reactions having any $|a_{ij}|=2$',
                  'Molecule-number-conserving reactions', # r'Reactions with $\sum_ja_{ij}$ = 0', 
                  'Total molecule-number change', # r'$\sum_i\left|\sum_ja_{ij}\right|$', 
                  'Stoichiometric coefficients of magnitude two', # r'Edges with $|a_{ij}|=2$', 
                  'Mean absolute stoichiometric coefficient', # r'Mean $(|a_{ij}|)$',
                  r'Reactions with $\left|\sum_ja_{ij}\right|=1$', r'Reactions with $\left|\sum_ja_{ij}\right|=2$',
                  r'Number of $1 \leftrightarrow 1$ reactions',
                  r'Number of $1 \leftrightarrow 2$ reactions',
                  r'Number of $1 \leftrightarrow 3$ reactions',
                  r'Number of $2 \leftrightarrow 2$ reactions',
                  r'Number of $2 \leftrightarrow 3$ reactions',
                  r'Number of $3 \leftrightarrow 3$ reactions',
                  'Mean reaction order', # 'Mean mass-action order of a reaction',
                  'High-order reactions', #'Number of reactions with mass-action order = 3',
                  'Shannon entropy of the reaction-type distribution (nats)', #'Reaction type entropy (nats)',
                  'Species participating in 1 reaction',
                  'Species participating in 2 reactions',
                  'Species participating in more than 2 reactions',
                  'Species with a coefficient of magnitude two', # r'Species appearing with $|a_{ij}|=2$ in some reaction',
                  'Species with unequal stoichiometry', # 'Unequal stoichiometry of the same species\nacross competing pathways',
                  'Stoichiometric spread', # r'Sum over species of $(\max|a_{ij}|-\min|a_{ij}|$)',
                  'Reaction coupling density', # r'Fraction of reaction pairs sharing $\geq 1$ species', 
                  'Mean number of coupled reactions', #'Mean number of other reactions sharing a species',
                  'Rank of the stoichiometric matrix',
                  'Number of conservation laws',
                  'Number of complexes',
                  'Number of linkage classes',
                  'Stoichiometric density', 
                  'Condition number of the stoichiometric matrix', # r'$\log_{10}$ of largest / smallest non-zero singular value'+'\nof stoichiometric matrix',
                  'Reactions touched by a substrate',
                  'Reactions active at the start', # r'Reactions active at $t=0$',
                  r'Substrate-reaction edges with $|a_{ij}|=2$',
                  'Mean substrate stoichiometric coefficient', # r'Mean $|a_{ij}|$ over substrate edges',
                  'Substrates with unequal stoichiometry', # r'Substrates entering with different $|a_{ij}|$'+'\nin different reactions',
                  'Mean reactions per substrate',
                  'Min reactions per substrate',
                  'Max reactions per substrate',
              ]




# 'Deficiency','|sum(nu)| maximised over reactions', 'max_abs_nu','max mass-action order of a reaction','edges with |nu| = 1', 'Number of independent cycles','Number of reactions in cycles',
#'sub_act0_b','sub_act0_c','sub_act0_d','sub_act0_e','sub_act0_f','sub_act0_g','sub_act0_h','sub_act0_i','sub_act0_j','sub_act0_k','sub_act0_l','sub_act0_m','sub_act0_n','sub_act0_o','sub_act0_p',
#'species in the closure (substrates included)','reactions active in the closure','Depth of substrate closure',              
#'sub_reach_b','sub_reach_c','sub_reach_d','sub_reach_e','sub_reach_f','sub_reach_g','sub_reach_h','sub_reach_i','sub_reach_j','sub_reach_k','sub_reach_l','sub_reach_m','sub_reach_n','sub_reach_o','sub_reach_p',
#'sum_abs_nu',

# feature_labels_scaled = [
# 'n_types_present_pr',
# 'n_nonunit_rxns_pr',
# 'n_dnu_zero_rxns_pr',
# 'sum_abs_dnu_pr',
# 'n_coef_abs2_pr',
# 'n_dnu_abs1_pr',
# 'n_dnu_abs2plus_pr',
# 'n_rxn_shape_1_1_pr',
# 'n_rxn_shape_1_2_pr',
# 'n_rxn_shape_1_3_pr',
# 'n_rxn_shape_2_2_pr',
# 'n_rxn_shape_2_3_pr',
# 'n_rxn_shape_3_3_pr',
# 'n_rxn_order_ge3_pr',
# 'type_entropy_pr',
# 'n_species_deg1_ps',
# 'n_species_deg2_ps',
# 'n_species_deg3plus_ps',
# 'n_species_nu2_pr',
# 'n_species_mixed_nu_pr',
# 'sum_nu_spread_pr',
# 'rxn_coupling_density_pr',
# 'mean_rxn_neighbours_pr',
# 'stoich_rank_pr',
# 'n_conservation_laws_pr',
# 'n_complexes_pr',
# 'n_linkage_classes_pr',
# 'sub_n_rxn_touched_pr',
# 'sub_n_rxn_active0_pr',
# 'sub_n_edges_pr',
# 'sub_n_coef_abs1_pr',
# 'sub_n_coef_abs2plus_pr',
# 'sub_n_mixed_nu_pr',
# 'sub_n_rxn_multi_pr'
# ]

# feature_cols = feature_cols + feature_cols_scaled
# feature_labels = feature_labels + feature_labels_scaled

feature_dict = dict(zip(feature_cols, feature_labels))

print('feature_cols', len(feature_cols))

print('feature_labels', len(feature_labels))

for i, (feature, label) in enumerate(zip(feature_cols, feature_labels)):
    print(f"{i+1}) {feature}: {label}")


# print(combined_df_3['sum_nu_spread'].describe())

# sys.exit()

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


# def print_correlations_all(df3r,df2r,df1r):
#     for feature in feature_cols:
#         for target in target_cols:
#             print(f"{feature_dict[feature]},",
#                 f"{df3r[feature].corr(df3r[target]):.2f},{mutual_info_regression(df3r[[feature]], df3r[target])[0]:.2f},",
#                 f"{df2r[feature].corr(df2r[target]):.2f},{mutual_info_regression(df2r[[feature]], df2r[target])[0]:.2f},"
#                 f"{df1r[feature].corr(df1r[target]):.2f},{mutual_info_regression(df1r[[feature]], df1r[target])[0]:.2f}")
# print_correlations_all(combined_df_3,combined_df_2,combined_df_1)

def print_correlations_all(df3r, df2r, df1r):
    

    def get_metrics(df, feat, targ):
        valid = df[[feat, targ]].dropna()
        # mutual_info_regression requires at least 4 samples by default (n_neighbors=3)
        if len(valid) <= 3:
            return "nan,nan"
        corr = valid[feat].corr(valid[targ])
        mi = mutual_info_regression(valid[[feat]], valid[targ], random_state=42)[0]
        return f"{corr:.2f},{mi:.2f}"

    for feature in feature_cols:
        for target in target_cols:
            m3 = get_metrics(df3r, feature, target)
            m2 = get_metrics(df2r, feature, target)
            m1 = get_metrics(df1r, feature, target)
            
            print(f"{feature_dict[feature]},{m3},{m2},{m1}")

print_correlations_all(combined_df_3, combined_df_2, combined_df_1)



# sys.exit()

# bins = 50
# cmap = 'Blues'

# outdirs = ['elem_graph_stat3', 'elem_graph_stat2', 'elem_graph_stat1']
# combined_dfs = [combined_df_3, combined_df_2, combined_df_1]
# for outdir, df in zip(outdirs, combined_dfs):
#     for feature in feature_cols:
#         plt.figure(figsize=(10, 6))
#         # plt.scatter(df[feature], df[result_column], alpha=0.5)
#         plt.hist2d(df[feature], df[result_column], bins=bins, cmap=cmap, density=True, cmin=1)
#         plt.xlabel(feature_dict[feature])
#         plt.ylabel(result_label)
#         outname = outdir + '/' + feature +'.png'
#         plt.savefig(outname, dpi=300, bbox_inches="tight")
#         plt.close()




bins = 50
cmap = 'Blues'
y_min, y_max = 0, 0.7

outdirs = ['elem_graph_stat3', 'elem_graph_stat2', 'elem_graph_stat1']
combined_dfs = [combined_df_3, combined_df_2, combined_df_1]

for outdir, df in zip(outdirs, combined_dfs):
    os.makedirs(outdir, exist_ok=True)
    
    for feature in feature_cols:
        valid = df[[feature, result_column]].dropna()
        
        if valid.empty:
            print(f"Skipping {outdir}/{feature}: no valid non-NaN data.")
            continue
            
        plt.figure(figsize=(10, 6))
        
        # Set the bin boundaries to match your 0 to 0.6 y-range
        x_range = [valid[feature].min(), valid[feature].max()]
        plt.hist2d(
            valid[feature], 
            valid[result_column], 
            bins=bins, 
            range=[x_range, [y_min, y_max]], 
            cmap=cmap, 
            density=True, 
            cmin=1
        )
        
        plt.ylim(y_min, y_max)  # Lock the y-axis display limits
        # plt.colorbar(label='Density')
        plt.xlabel(feature_dict[feature])
        plt.ylabel(result_label)
        
        outname = os.path.join(outdir, f"{feature}.png")
        plt.savefig(outname, dpi=300, bbox_inches="tight")
        plt.close()
