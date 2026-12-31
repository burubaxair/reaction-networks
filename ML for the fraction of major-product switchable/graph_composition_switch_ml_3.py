import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

import sys

import textwrap

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, RepeatedKFold, RandomizedSearchCV, KFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from scipy.stats import randint, loguniform

from catboost import CatBoostRegressor

# Show all columns (no matter how many)
pd.set_option('display.max_columns', None)

# Show all rows (be careful if the DF is huge)
pd.set_option('display.max_rows', None)

# Prevent long text inside cells from being cut off
pd.set_option('display.max_colwidth', None)

# Increase width of the output display to prevent wrapping
pd.set_option('display.width', 1000)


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


# sys.exit()

graph_cols = ['n_species', 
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
                'reactant_effective_size_mean']

graph_file_3 = 'conc3r_a_graph_props.csv'
graph_file_2 = 'conc2r_a_graph_props.csv'
graph_file_1 = 'conc1r_a_graph_props.csv'

df_graph_3  = pd.read_csv(graph_file_3, usecols = ['basename'] + graph_cols)
df_graph_2  = pd.read_csv(graph_file_2, usecols = ['basename'] + graph_cols)
df_graph_1  = pd.read_csv(graph_file_1, usecols = ['basename'] + graph_cols)

print("Graphs")
print("df_graph_3", len(df_graph_3))
print("df_graph_2", len(df_graph_2))
print("df_graph_1", len(df_graph_1))
print()


el_graph_cols = ['n_types_present',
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


el_graph_file_3 = 'conc3r_a_elementary_graph_composition.csv'
el_graph_file_2 = 'conc2r_a_elementary_graph_composition.csv'
el_graph_file_1 = 'conc1r_a_elementary_graph_composition.csv'

df_el_graph_3  = pd.read_csv(el_graph_file_3, usecols = ['filebase'] + el_graph_cols)
df_el_graph_2  = pd.read_csv(el_graph_file_2, usecols = ['filebase'] + el_graph_cols)
df_el_graph_1  = pd.read_csv(el_graph_file_1, usecols = ['filebase'] + el_graph_cols)


print("El Graphs")
print("df_el_graph_3", len(df_el_graph_3))
print("df_el_graph_2", len(df_el_graph_2))
print("df_el_graph_1", len(df_el_graph_1))
print()

# sys.exit()

left_on = 'filebase'
right_on = 'basename'
g_df_3 = pd.merge(df3, df_graph_3, how='inner', left_on=left_on, right_on=right_on)
g_df_2 = pd.merge(df2, df_graph_2, how='inner', left_on=left_on, right_on=right_on)
g_df_1 = pd.merge(df1, df_graph_1, how='inner', left_on=left_on, right_on=right_on)

g_df_3 = g_df_3.drop(columns=['basename'])
g_df_2 = g_df_2.drop(columns=['basename'])
g_df_1 = g_df_1.drop(columns=['basename'])

print("g_df")
print("g_df_3", len(g_df_3))
print("g_df_2", len(g_df_2))
print("g_df_1", len(g_df_1))
print()

print(g_df_3.columns.tolist(),'\n')

# sys.exit()

combined_df_3 = pd.merge(g_df_3, df_el_graph_3, how='inner')
combined_df_2 = pd.merge(g_df_2, df_el_graph_2, how='inner')
combined_df_1 = pd.merge(g_df_1, df_el_graph_1, how='inner')
print("Combined")
print("combined_df_3", len(combined_df_3))
print("combined_df_2", len(combined_df_2))
print("combined_df_1", len(combined_df_1))
print()


print(combined_df_3.columns.tolist(),'\n')

feature_cols = graph_cols + el_graph_cols

target_cols = [result_column]

print("Features")
print(feature_cols,'\n')
print("Target")
print(target_cols,'\n')

feature_labels = [
    "Number of substances",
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
    "Mean number of non-redundant contacts in each substrate's neighbourhood",
'Number of distinct elementary reaction types', # 'Number of elementary reaction types',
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

if len(feature_cols) != len(feature_labels):
    raise ValueError(f"Number of feature names ({len(feature_cols)}) does not match number of labels ({len(feature_labels)}).")


# sys.exit()

FEATURE_LABELS = dict(zip(feature_cols, feature_labels))

TARGET = result_column
RANDOM_STATE = 42

N_SPLITS = 5
N_REPEATS = 3
N_PERMUTATIONS = 5
TEST_SIZE = 0.20

FEATURE_COUNTS = [10, 20]

OUTPUT_DIR = "advanced_feature_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

datasets = {
    "1_reactant": combined_df_1,
    "2_reactants": combined_df_2,
    "3_reactants": combined_df_3,
}


def prepare_data(df, feature_cols, target):
    
    df = df.copy()
    
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found.")
    
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print(f"Features absent from dataframe: {missing}")
    
    available = [c for c in feature_cols if c in df.columns]
    
    X = df[available].copy()
    
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    
    if non_numeric:
        raise ValueError(f"Non-numerical features: {non_numeric}")
    
    X = X.replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(df[target], errors="coerce")
    
    valid = y.notna() & np.isfinite(y)
    
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)
    
    constant = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    if constant:
        print(f"Removing constant features: {constant}")
        X = X.drop(columns=constant)
   
    if X.shape[1] == 0:
        raise ValueError("No usable features.")
    
    return X, y


def create_models():
    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=400,
            max_features=0.8,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=400,
            max_features=0.8,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=3,
            loss="huber",
            random_state=RANDOM_STATE
        ),
        "CatBoost": CatBoostRegressor(
            iterations=600,
            depth=7,
            learning_rate=0.05,
            loss_function="RMSE",
            random_seed=RANDOM_STATE,
            verbose=False,
            thread_count=-1,
            allow_writing_files=False
        )
    }
    return models


def get_hyperparameter_spaces():
    spaces = {
        "RandomForest": {
            "model__n_estimators": randint(300, 901),
            "model__max_features": [0.5, 0.7, 0.9, 1.0],
            "model__max_depth": [None, 10, 20, 30],
            "model__min_samples_split": randint(2, 11),
            "model__min_samples_leaf": randint(1, 6)
        },
        "ExtraTrees": {
            "model__n_estimators": randint(300, 901),
            "model__max_features": [0.5, 0.7, 0.9, 1.0],
            "model__max_depth": [None, 10, 20, 30],
            "model__min_samples_split": randint(2, 11),
            "model__min_samples_leaf": randint(1, 6)
        },
        "GradientBoosting": {
            "model__n_estimators": randint(200, 701),
            "model__learning_rate": loguniform(0.01, 0.15),
            "model__max_depth": randint(2, 6),
            "model__min_samples_leaf": randint(1, 8),
            "model__subsample": [0.7, 0.85, 1.0],
            "model__loss": ["huber", "squared_error"]
        },
        "CatBoost": {
            "model__iterations": randint(400, 1201),
            "model__depth": randint(4, 10),
            "model__learning_rate": loguniform(0.01, 0.15),
            "model__l2_leaf_reg": loguniform(1, 10),
            "model__random_strength": loguniform(0.1, 5)
        }
    }

    return spaces


def create_pipeline(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", estimator)
    ])


from collections import Counter

def calculate_metrics(y_true, predictions):
    return {
        "R2": r2_score(y_true, predictions),
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions))
    }

def repeated_cv_analysis(X, y, dataset_name, output_dir):

    os.makedirs(output_dir, exist_ok=True)
    
    models = create_models()
    
    splitter = RepeatedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE
    )
    
    feature_names = list(X.columns)
    
    frequency10 = Counter()
    frequency20 = Counter()
    
    importance_sum = pd.Series(0.0, index=feature_names)
    
    fold_results = []
    
    fold_rankings = []
    
    splits = list(splitter.split(X))
    
    print(f"\nRunning {len(splits)} CV folds for {dataset_name}")
    for fold_no, (train_idx, val_idx) in enumerate(splits, 1):
        X_outer_train = X.iloc[train_idx]
        y_outer_train = y.iloc[train_idx]
        X_outer_val = X.iloc[val_idx]
        y_outer_val = y.iloc[val_idx]
        # Internal split for feature ranking
        rank_train_idx, rank_val_idx = train_test_split(
            np.arange(len(train_idx)),
            test_size=0.20,
            random_state=RANDOM_STATE + fold_no
        )
        X_rank_train = X_outer_train.iloc[rank_train_idx]
        y_rank_train = y_outer_train.iloc[rank_train_idx]
        X_rank_val = X_outer_train.iloc[rank_val_idx]
        y_rank_val = y_outer_train.iloc[rank_val_idx]
        # Rank features using Random Forest permutation importance
        ranking_model = create_pipeline(
            RandomForestRegressor(
                n_estimators=300,
                max_features=0.8,
                min_samples_leaf=3,
                random_state=RANDOM_STATE + fold_no,
                n_jobs=-1
            )
        )
        ranking_model.fit(X_rank_train, y_rank_train)
        perm = permutation_importance(
            ranking_model,
            X_rank_val,
            y_rank_val,
            scoring="r2",
            n_repeats=N_PERMUTATIONS,
            random_state=RANDOM_STATE + fold_no,
            n_jobs=1,
            max_samples=0.7
        )
        importance = pd.Series(
            perm.importances_mean,
            index=feature_names
        ).sort_values(ascending=False)
        top10 = importance.head(min(10, len(importance))).index.tolist()
        top20 = importance.head(min(20, len(importance))).index.tolist()
        frequency10.update(top10)
        frequency20.update(top20)
        importance_sum = importance_sum.add(importance, fill_value=0)
        ranking_df = importance.rename("Importance").reset_index()
        ranking_df.columns = ["Feature", "Importance"]
        ranking_df["Fold"] = fold_no
        fold_rankings.append(ranking_df)
        feature_sets = {
            "all": feature_names,
            "top10": top10,
            "top20": top20
        }
        print(f"Fold {fold_no}/{len(splits)}")
        for model_name, estimator in models.items():
            for set_name, selected in feature_sets.items():
                pipeline = create_pipeline(
                    estimator.__class__(**estimator.get_params())
                )
                pipeline.fit(
                    X_outer_train[selected],
                    y_outer_train
                )
                predictions = pipeline.predict(
                    X_outer_val[selected]
                )
                metrics = calculate_metrics(
                    y_outer_val,
                    predictions
                )
                fold_results.append({
                    "Dataset": dataset_name,
                    "Fold": fold_no,
                    "Model": model_name,
                    "Feature_set": set_name,
                    "N_features": len(selected),
                    **metrics
                })
    
    results = pd.DataFrame(fold_results)
    rankings = pd.concat(fold_rankings, ignore_index=True)
    
    # Summarize model performance
    summary = results.groupby(
        ["Model", "Feature_set", "N_features"]
    ).agg(
        R2_mean=("R2", "mean"),
        R2_std=("R2", "std"),
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std")
    ).reset_index()
    
    # Summarize feature-selection stability
    stability = pd.DataFrame({
        "Feature": feature_names,
        "Top10_count": [frequency10[f] for f in feature_names],
        "Top20_count": [frequency20[f] for f in feature_names],
        "Mean_permutation_importance": [
            importance_sum[f] / len(splits)
            for f in feature_names
        ]
    })
    
    stability["Top10_frequency"] = (
        stability["Top10_count"] / len(splits)
    )
    
    stability["Top20_frequency"] = (
        stability["Top20_count"] / len(splits)
    )
    
    stability = stability.sort_values(
        ["Top20_count", "Mean_permutation_importance"],
        ascending=False
    ).reset_index(drop=True)
    
    # Save outputs
    results.to_csv(
        os.path.join(output_dir, "cv_fold_results.csv"),
        index=False
    )
    summary.to_csv(
        os.path.join(output_dir, "cv_model_comparison.csv"),
        index=False
    )
    stability.to_csv(
        os.path.join(output_dir, "feature_stability.csv"),
        index=False
    )
    rankings.to_csv(
        os.path.join(output_dir, "fold_feature_rankings.csv"),
        index=False
    )
    
    return {
        "fold_results": results,
        "summary": summary,
        "stability": stability,
        "rankings": rankings,
        "splits": splits
    }


def tune_models(X_train, y_train, stability, dataset_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    models = create_models()
    search_spaces = get_hyperparameter_spaces()

    feature_names = list(X_train.columns)

    stable10 = stability.sort_values(
        ["Top10_count", "Mean_permutation_importance"],
        ascending=False
    )["Feature"].head(10).tolist()

    stable20 = stability.sort_values(
        ["Top20_count", "Mean_permutation_importance"],
        ascending=False
    )["Feature"].head(20).tolist()

    feature_sets = {
        "all": feature_names,
        "top10": stable10,
        "top20": stable20
    }

    cv_splitter = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    tuned_models = {}
    tuning_results = []

    for model_name, estimator in models.items():

        # Avoid nested parallelization
        if "n_jobs" in estimator.get_params():
            estimator.set_params(n_jobs=1)

        if model_name == "CatBoost":
            estimator.set_params(thread_count=1)

        for set_name, selected in feature_sets.items():

            print(
                f"\nTuning {model_name} "
                f"using {set_name} features — {dataset_name}"
            )

            pipeline = create_pipeline(estimator)

            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=search_spaces[model_name],
                n_iter=20,
                scoring="r2",
                cv=cv_splitter,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=1,
                refit=True,
                return_train_score=False
            )

            search.fit(X_train[selected], y_train)

            tuned_models[(model_name, set_name)] = search.best_estimator_

            tuning_results.append({
                "Dataset": dataset_name,
                "Model": model_name,
                "Feature_set": set_name,
                "N_features": len(selected),
                "Best_CV_R2": search.best_score_,
                "Best_parameters": str(search.best_params_)
            })

            print(f"Best CV R2: {search.best_score_:.5f}")
            print(f"Best parameters: {search.best_params_}")

    tuning_results = pd.DataFrame(tuning_results)

    tuning_results.to_csv(
        os.path.join(output_dir, "hyperparameter_optimization.csv"),
        index=False
    )

    return tuned_models, tuning_results


def final_test_comparison(X_train, y_train, X_test, y_test, stability, dataset_name, output_dir, tuned_models):
    os.makedirs(output_dir, exist_ok=True)

    feature_names = list(X_train.columns)

    # Identify stable top 10 and top 20 features
    stable10 = stability.sort_values(
        ["Top10_count", "Mean_permutation_importance"],
        ascending=False
    )["Feature"].head(10).tolist()

    stable20 = stability.sort_values(
        ["Top20_count", "Mean_permutation_importance"],
        ascending=False
    )["Feature"].head(20).tolist()

    feature_sets = {
        "all": feature_names,
        "top10": stable10,
        "top20": stable20
    }

    results = []
    fitted_models = {}

    # Evaluate each optimized model on the independent test set
    for (model_name, set_name), pipeline in tuned_models.items():

        selected = feature_sets[set_name]

        X_test_selected = X_test[selected]

        predictions = pipeline.predict(X_test_selected)

        metrics = calculate_metrics(y_test, predictions)

        results.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Feature_set": set_name,
            "N_features": len(selected),
            **metrics
        })

        fitted_models[(model_name, set_name)] = pipeline

        # Save optimized model and its required features
        joblib.dump(
            {
                "model": pipeline,
                "features": selected,
                "target": TARGET,
                "dataset": dataset_name
            },
            os.path.join(
                output_dir,
                f"{model_name}_{set_name}_model.joblib"
            )
        )

    # Compile and save test results
    results = pd.DataFrame(results)

    results = results.sort_values(
        "R2",
        ascending=False
    ).reset_index(drop=True)

    results.to_csv(
        os.path.join(output_dir, "final_test_comparison.csv"),
        index=False
    )

    print("\nFINAL TEST COMPARISON")
    print(results.to_string(index=False))

    print("\nStable top 10:")
    print(stable10)

    print("\nStable top 20:")
    print(stable20)

    return results, fitted_models, stable10, stable20

def plot_model_comparison(results, dataset_name, output_dir):
    for metric in ["R2", "MAE", "RMSE"]:
        pivot = results.pivot(
            index="Model",
            columns="Feature_set",
            values=metric
        )
        ax = pivot.plot(
            kind="bar",
            figsize=(10, 6),
            width=0.8
        )
        ax.set_title(f"{metric}: {dataset_name}")
        ax.set_ylabel(metric)
        ax.set_xlabel("Model")
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, f"model_comparison_{metric}.png"),
            dpi=300
        )
        plt.close()


def run_shap_analysis(fitted_pipeline, X_test, output_dir, dataset_name, feature_set_name="Top20", max_samples=500):
    model = fitted_pipeline.named_steps["model"]
    imputer = fitted_pipeline.named_steps["imputer"]
    expected_features = list(imputer.feature_names_in_)

    X_test = X_test[expected_features]
    X_sample = X_test.sample(min(max_samples, len(X_test)), random_state=RANDOM_STATE)
    X_transformed = pd.DataFrame(imputer.transform(X_sample), columns=expected_features, index=X_sample.index)
    
    features = list(X_transformed.columns)
    labels = [FEATURE_LABELS.get(f, f) for f in features]
    explainer = shap.TreeExplainer(model)
    
    shap_values = explainer(X_transformed)
    shap_values = shap.Explanation(values=shap_values.values, base_values=shap_values.base_values, data=X_transformed.values, feature_names=labels)
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    shap_importance = pd.DataFrame({"Feature": features, "Label": labels, "Mean_abs_SHAP": mean_abs_shap}).sort_values("Mean_abs_SHAP", ascending=False)
    shap_importance.to_csv(os.path.join(output_dir, f"{dataset_name}_{feature_set_name}_SHAP_importance.csv"), index=False)
    
    plt.figure(figsize=(12, 9))
    shap.plots.beeswarm(shap_values, max_display=min(20, len(features)), show=False)
    plt.title(f"SHAP summary — {dataset_name} ({feature_set_name})")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_{feature_set_name}_SHAP_beeswarm.png"), dpi=300, bbox_inches="tight")
    plt.close()
    
    for feature in shap_importance["Feature"].head(6):
        feature_index = features.index(feature)
        plt.figure(figsize=(8, 6))
        shap.plots.scatter(shap_values[:, feature_index], color=shap_values, show=False)
        plt.xlabel(FEATURE_LABELS.get(feature, feature))
        plt.ylabel("SHAP value")
        plt.title(f"{FEATURE_LABELS.get(feature, feature)} — {dataset_name}")
        plt.tight_layout()
        safe_name = feature.replace("/", "_").replace("\\", "_")
        plt.savefig(os.path.join(output_dir, f"{dataset_name}_{feature_set_name}_SHAP_dependence_{safe_name}.png"), dpi=300, bbox_inches="tight")
        plt.close()
    return shap_importance

def plot_feature_stability(stability, output_dir, dataset_name):
    for count_col, filename, title in [
        ("Top10_count", "feature_stability_top10.png", "Feature selection frequency (Top 10)"),
        ("Top20_count", "feature_stability_top20.png", "Feature selection frequency (Top 20)")
    ]:
        if count_col not in stability.columns:
            continue
        top = stability.sort_values(count_col, ascending=True).tail(20).copy()
        labels = [textwrap.fill(FEATURE_LABELS.get(f, f), width=42) for f in top["Feature"]]
        fig, ax = plt.subplots(figsize=(12, max(6, 0.38 * len(top))))
        ax.barh(labels, top[count_col])
        ax.set_xlabel("Number of CV folds")
        ax.set_title(f"{title} — {dataset_name}")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{dataset_name}_{filename}"), dpi=300, bbox_inches="tight")
        plt.close(fig)

def run_full_analysis(df, dataset_name, feature_cols, target=TARGET):
    
    print("\n" + "=" * 75)
    print(f"DATASET: {dataset_name}")
    print("=" * 75)

    output_dir = os.path.join(OUTPUT_DIR, dataset_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepare data
    X, y = prepare_data(df, feature_cols, target)
    print(f"\nObservations: {len(X)}")
    print(f"Features: {X.shape[1]}")
    
    # Final train/test split
    indices = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )
    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    print(f"Training observations: {len(X_train)}")
    print(f"Test observations: {len(X_test)}")
    
    # Repeated cross-validation
    cv = repeated_cv_analysis(
        X_train,
        y_train,
        dataset_name,
        output_dir
    )

    # Hyperparameter optimization
    tuned_models, tuning_results = tune_models(
        X_train,
        y_train,
        cv["stability"],
        dataset_name,
        output_dir
    )
        
    # Final test comparison
    test_results, fitted_models, stable10, stable20 = final_test_comparison(
        X_train,
        y_train,
        X_test,
        y_test,
        cv["stability"],
        dataset_name,
        output_dir,
        tuned_models
    )
    
    # Plot model comparison
    plot_model_comparison(
        test_results,
        dataset_name,
        output_dir
    )
    
    # Select the best optimized model based on top-20 CV performance
    top20_tuning = tuning_results[
        tuning_results["Feature_set"] == "top20"
    ]

    best_model_name = top20_tuning.sort_values(
        "Best_CV_R2",
        ascending=False
    ).iloc[0]["Model"]

    print(f"\nBest optimized CV model using top 20 features: {best_model_name}")
    
    # SHAP analysis on the independent test set
    best_pipeline = fitted_models[(best_model_name, "top20")]
    shap_importance = run_shap_analysis(
        best_pipeline,
        X_test[stable20],
        output_dir,
        dataset_name,
        feature_set_name="Top20"
    )
    
    # Save summary
    summary = {
        "dataset": dataset_name,
        "n_observations": len(X),
        "n_features": X.shape[1],
        "stable_top10": stable10,
        "stable_top20": stable20,
        "best_cv_model": best_model_name,
        "cv_results": cv["summary"],
        "hyperparameter_optimization": tuning_results,
        "feature_stability": cv["stability"],
        "test_results": test_results,
        "shap_importance": shap_importance
    }
    
    joblib.dump(
        summary,
        os.path.join(output_dir, "analysis_summary.joblib")
    )

    return summary

all_results = {}

for name, df in datasets.items():
    all_results[name] = run_full_analysis(
        df=df,
        dataset_name=name,
        feature_cols=feature_cols,
        target=TARGET
    )

def compare_feature_reduction(results):
    comparison = []
    for model_name in results["Model"].unique():
        subset = results[results["Model"] == model_name]
        all_row = subset[subset["Feature_set"] == "all"].iloc[0]
        for feature_set in ["top10", "top20"]:
            row = subset[subset["Feature_set"] == feature_set].iloc[0]
            comparison.append({
                "Model": model_name,
                "Feature_set": feature_set,
                "R2_all": all_row["R2"],
                "R2_reduced": row["R2"],
                "R2_difference": all_row["R2"] - row["R2"],
                "MAE_all": all_row["MAE"],
                "MAE_reduced": row["MAE"],
                "MAE_increase_percent": 100 * (row["MAE"] / all_row["MAE"] - 1),
                "RMSE_all": all_row["RMSE"],
                "RMSE_reduced": row["RMSE"]
            })
    return pd.DataFrame(comparison)


for name, result in all_results.items():
    print(f"\n{name}")
    comparison = compare_feature_reduction(result["test_results"])
    print(comparison.to_string(index=False))