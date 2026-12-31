import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import sys

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error 
from sklearn.dummy import DummyRegressor

from scipy.stats import spearmanr

RANDOM_STATE = 42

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


TARGET = result_column

TEST_SIZE = 0.20

OUTPUT_DIR = "feature_analysis"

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
    
    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Features not found: {missing}")
    
    df = df.dropna(subset=[target])
    
    X = df[feature_cols].select_dtypes(include=[np.number]).copy()
    
    if X.shape[1] != len(feature_cols):
        raise ValueError("Some selected features are not numerical.")
    
    X = X.replace([np.inf, -np.inf], np.nan)
    valid_columns = [col for col in X.columns if X[col].nunique(dropna=True) > 1]
    X = X[valid_columns]
    y = pd.to_numeric(df[target], errors="coerce")
    valid_rows = y.notna()
    X = X.loc[valid_rows]
    y = y.loc[valid_rows]
    if not np.isfinite(y).all():
        raise ValueError("Target contains non-finite values.")
    return X, y

for name, df in datasets.items():

    print(f"\n{name}")
    print("Rows:", len(df))
    print("Target range:",
          df[TARGET].min(),
          df[TARGET].max())


def analyze_correlations(X, dataset_name, output_dir):

    corr = X.corr(method="spearman")

    # Save complete correlation matrix
    corr.to_csv(os.path.join(output_dir, f"{dataset_name}_correlations.csv") )

    # Plot correlation matrix
    plt.figure(figsize=(22, 18))

    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        xticklabels=True,
        yticklabels=True
    )

    plt.title(f"Feature correlations: {dataset_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_correlation_matrix.png"), dpi=300)
    plt.close()

    # Extract highly correlated pairs
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = upper.stack().reset_index()
    pairs.columns = ["Feature 1", "Feature 2", "Correlation"]
    pairs["Abs correlation"] = pairs["Correlation"].abs()
    pairs = pairs.sort_values("Abs correlation", ascending=False)
    highly_correlated = pairs[pairs["Abs correlation"] >= 0.90]
    highly_correlated.to_csv(os.path.join(output_dir, f"{dataset_name}_high_correlations.csv"), index=False)

    print("\nHighly correlated feature pairs:")
    print(highly_correlated.head(20).to_string(index=False))

    return corr, highly_correlated

def create_model(random_state=42):

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),

        ("rf", RandomForestRegressor(
            n_estimators=300,
            max_features=0.8,
            min_samples_leaf=3,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1
        ))
    ])

    return model

def calculate_importance(model, X_val, y_val, dataset_name, output_dir):

    result = permutation_importance(
        model,
        X_val,
        y_val,
        n_repeats=5,
        random_state=42,
        scoring="r2",
        n_jobs=-1,
        max_samples=0.5
    )

    importance = pd.DataFrame({
        "Feature": X_val.columns,
        "Importance_mean": result.importances_mean,
        "Importance_std": result.importances_std
    })

    importance = importance.sort_values("Importance_mean", ascending=False).reset_index(drop=True)
    importance.to_csv(os.path.join(output_dir, f"{dataset_name}_permutation_importance.csv"), index=False)

    # Plot top 25 features
    top = importance.head(25).sort_values("Importance_mean")

    plt.figure(figsize=(10, 9))

    plt.barh(top["Feature"], top["Importance_mean"], xerr=top["Importance_std"], capsize=3)

    plt.xlabel("Decrease in R² after permutation")
    plt.ylabel("Feature")
    plt.title(f"Permutation importance: {dataset_name}")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_feature_importance.png"), dpi=300)
    plt.close()

    return importance

def select_features(X_train, y_train, X_val, y_val, importance, feature_counts=(5, 10, 15, 20, 30)):

    results = []

    best_features = None
    best_model = None
    best_score = -np.inf

    for n in feature_counts:
        n = min(n, len(importance))
        selected = importance["Feature"].head(n).tolist()
        model = create_model()
        model.fit(X_train[selected], y_train)
        predictions = model.predict(X_val[selected])
        r2 = r2_score(y_val, predictions)
        mae = mean_absolute_error(y_val, predictions)
        rmse = np.sqrt(mean_squared_error(y_val, predictions))
        results.append({
            "n_features": n,
            "R2": r2,
            "MAE": mae,
            "RMSE": rmse
        })

        print(
            f"{n:3d} features | "
            f"R² = {r2:.4f} | "
            f"MAE = {mae:.5f} | "
            f"RMSE = {rmse:.5f}"
        )

        if r2 > best_score:
            best_score = r2
            best_features = selected
            best_model = model

    results = pd.DataFrame(results)

    return best_features, best_model, results


def evaluate_final_model(X_train, y_train, X_val, y_val, X_test, y_test, selected_features):

    # Combine training and validation data
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])

    # Final Random Forest
    final_model = create_model()
    final_model.fit(X_train_full[selected_features], y_train_full)
    predictions = final_model.predict(X_test[selected_features])

    # Baseline model
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train_full[selected_features], y_train_full)
    baseline_predictions = baseline.predict(X_test[selected_features])

    metrics = {
        "Model": {
            "R2": r2_score(y_test, predictions),
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(
                mean_squared_error(y_test, predictions)
            )
        },

        "Baseline": {
            "R2": r2_score(y_test, baseline_predictions),
            "MAE": mean_absolute_error(
                y_test, baseline_predictions
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_test, baseline_predictions
                )
            )
        }
    }

    print("\nFinal test results:")

    for name, values in metrics.items():
        print(f"\n{name}")
        for metric, value in values.items():
            print(f"{metric}: {value:.5f}")

    return final_model, metrics, predictions



def run_analysis(df, dataset_name, target=TARGET):

    print("\n" + "=" * 65)
    print(f"ANALYSIS: {dataset_name}")
    print("=" * 65)

    output_dir = os.path.join(OUTPUT_DIR, dataset_name)
    os.makedirs(output_dir, exist_ok=True)

    # ----------------------------------
    # Prepare data
    # ----------------------------------

    X, y = prepare_data(df, feature_cols, target)

    print("\nDataset shape:", X.shape)
    print("Number of features:", X.shape[1])
    print("Number of observations:", len(X))

    # ----------------------------------
    # Correlation analysis
    # ----------------------------------

    corr, high_corr = analyze_correlations(X, dataset_name, output_dir)

    # ----------------------------------
    # Train / validation / test split
    # ----------------------------------

    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=RANDOM_STATE)

    print("\nData split:")
    print("Training:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    # ----------------------------------
    # Train model using all features
    # ----------------------------------

    model = create_model()
    model.fit(X_train, y_train)
    val_predictions = model.predict(X_val)
    print("\nInitial model performance:")
    print("Validation R²:", round(r2_score(y_val, val_predictions), 4))

    # ----------------------------------
    # Permutation importance
    # ----------------------------------

    importance = calculate_importance(model, X_val, y_val, dataset_name, output_dir)

    print("\nTop 20 features:")
    print(importance.head(20).to_string(index=False))

    # ----------------------------------
    # Feature selection
    # ----------------------------------

    feature_counts = [5, 10, 15, 20, 30, X.shape[1]]
    feature_counts = sorted(set(min(n, X.shape[1]) for n in feature_counts))
    selected_features, _, selection_results = select_features(X_train, y_train, X_val, y_val, importance, feature_counts)
    selection_results.to_csv(os.path.join(output_dir, "feature_count_comparison.csv"), index=False)

    print("\nSelected features:")
    for i, feature in enumerate(selected_features, 1):
        print(f"{i:2d}. {feature}")

    # Plot feature count vs performance
    plt.figure(figsize=(8, 5))

    plt.plot(selection_results["n_features"], selection_results["R2"], marker="o")

    plt.xlabel("Number of features")
    plt.ylabel("Validation R²")
    plt.title(f"Feature selection: {dataset_name}")

    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "feature_count_vs_R2.png"), dpi=300)
    plt.close()

    # ----------------------------------
    # Final model and test evaluation
    # ----------------------------------

    final_model, metrics, predictions = evaluate_final_model(X_train, y_train, X_val, y_val, X_test, y_test, selected_features)

    # ----------------------------------
    # Save model and information
    # ----------------------------------

    model_data = {
        "model": final_model,
        "features": selected_features,
        "target": target,
        "dataset_name": dataset_name
    }

    joblib.dump(model_data, os.path.join(output_dir, "final_model.joblib"))

    # Save test predictions
    prediction_results = pd.DataFrame({
        "Actual": y_test,
        "Predicted": predictions
    })

    prediction_results.to_csv(os.path.join(output_dir, "test_predictions.csv"))

    return {
        "model": final_model,
        "features": selected_features,
        "importance": importance,
        "correlations": corr,
        "high_correlations": high_corr,
        "selection_results": selection_results,
        "metrics": metrics
    }


all_results = {}

for name, df in datasets.items():

    all_results[name] = run_analysis(df, dataset_name=name)