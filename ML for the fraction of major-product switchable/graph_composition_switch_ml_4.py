import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from catboost import CatBoostRegressor

import sys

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

print('df columns', df3.columns.tolist(),'\n')

# sys.exit()

el_graph_cols = ['n_species','n_reactions','n_b','n_c','n_d','n_e','n_f','n_g','n_h','n_i','n_j','n_k','n_l','n_m','n_n','n_o','n_p']

el_graph_file_3 = 'conc3r_a_elementary_graph_composition.csv'
el_graph_file_2 = 'conc2r_a_elementary_graph_composition.csv'
el_graph_file_1 = 'conc1r_a_elementary_graph_composition.csv'

df_el_graph_3  = pd.read_csv(el_graph_file_3, usecols = ['filebase'] + el_graph_cols)
df_el_graph_2  = pd.read_csv(el_graph_file_2, usecols = ['filebase'] + el_graph_cols)
df_el_graph_1  = pd.read_csv(el_graph_file_1, usecols = ['filebase'] + el_graph_cols)

print('df_el_graph columns', df_el_graph_3.columns.tolist(),'\n')

# sys.exit()

combined_df_3 = pd.merge(df3, df_el_graph_3, how='inner')
combined_df_2 = pd.merge(df2, df_el_graph_2, how='inner')
combined_df_1 = pd.merge(df1, df_el_graph_1, how='inner')
print("Combined")
print("combined_df_3", len(combined_df_3))
print("combined_df_2", len(combined_df_2))
print("combined_df_1", len(combined_df_1))
print()

print('combined columns', combined_df_3.columns.tolist(),'\n')

datasets = {
    "1_substrate": combined_df_1,
    "2_substrates": combined_df_2,
    "3_substrates": combined_df_3
}

# sys.exit()

TARGET = "frac_high_yield_sw"

features_orig = ["n_b", "n_c", "n_d", "n_e", "n_f", "n_g", "n_h", "n_i", "n_j", "n_k", "n_l", "n_m", "n_n", "n_o", "n_p"]
features_frac = ['n_b_frac', 'n_c_frac', 'n_d_frac', 'n_e_frac', 'n_f_frac', 'n_g_frac', 'n_h_frac', 'n_i_frac', 'n_j_frac', 'n_k_frac', 'n_l_frac', 'n_m_frac', 'n_n_frac', 'n_o_frac', 'n_p_frac']
features_bin = ['n_b_bin', 'n_c_bin', 'n_d_bin', 'n_e_bin', 'n_f_bin', 'n_g_bin', 'n_h_bin', 'n_i_bin', 'n_j_bin', 'n_k_bin', 'n_l_bin', 'n_m_bin', 'n_n_bin', 'n_o_bin', 'n_p_bin']

features = {
    "features_orig": features_orig,
    "features_frac": features_frac,
    "features_bin": features_bin
}

for features_name, features_columns in features.items():
    print(features_name, len(features_columns), features_columns)
print()

# sys.exit()

for df_name, df in datasets.items():
    for col in features_orig:
        df[f'{col}_frac'] = df[col] / df['n_reactions']
        df[f'{col}_bin'] = (df[col] != 0).astype(int)
    print(df_name)
    print(df.columns.tolist())
    for features_name, features_columns in features.items():
        print(features_name)
        print(df[features_columns].head())
    print()

# sys.exit()

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
N_ITER = 150 # 60

OUTPUT_DIR = Path("fingerprint_vectors")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# HYPERPARAMETER SEARCH SPACES
# ============================================================

catboost_params = {
    "iterations": [300, 500, 700, 1000, 1300],
    "depth": [4, 5, 6, 7, 8, 9],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.1],
    "l2_leaf_reg": [1, 3, 5, 7, 9, 12],
    "random_strength": [0, 0.5, 1, 2, 5],
    "bagging_temperature": [0, 0.5, 1, 2, 5]
}

gradient_boosting_params = {
    "n_estimators": [100, 200, 300, 500, 700, 1000],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.1],
    "max_depth": [2, 3, 4, 5],
    "min_samples_split": [2, 5, 10, 15, 20],
    "min_samples_leaf": [2, 5, 10, 15, 20],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "max_features": [None, "sqrt", "log2"]
}

# ============================================================
# CROSS-VALIDATION
# ============================================================

cv = KFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_and_evaluate(df, dataset_name, features_columns, features_name, model_name, estimator, param_grid):

    print("\n" + "=" * 70)
    print(f"DATASET: {dataset_name}")
    print(f"FEATURES: {features_name}")
    print(f"MODEL: {model_name}")
    print("=" * 70)

    # Select features and target
    data = df[features_columns + [TARGET]].copy()

    # Remove rows with missing target values
    data = data.dropna(subset=[TARGET])

    X = data[features_columns]
    y = data[TARGET]

    # Independent 80/20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    print(f"Observations: {len(data)}")
    print(f"Training observations: {len(X_train)}")
    print(f"Test observations: {len(X_test)}")

    # Hyperparameter optimization using training data only
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_grid,
        n_iter=N_ITER,
        scoring="neg_mean_absolute_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        refit=True,
        return_train_score=True
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    print("\nBest hyperparameters:")
    print(search.best_params_)

    print(f"\nBest CV MAE: {-search.best_score_:.6f}")

    # Independent test-set evaluation
    y_pred = best_model.predict(X_test)

    test_r2 = r2_score(y_test, y_pred)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("\nIndependent test-set performance:")
    print(f"R2:   {test_r2:.6f}")
    print(f"MAE:  {test_mae:.6f}")
    print(f"RMSE: {test_rmse:.6f}")

    # Feature importance
    importance = pd.DataFrame({
        "feature": features_columns,
        "importance": best_model.feature_importances_
    }).sort_values("importance", ascending=False)

    print("\nFeature importance:")
    print(importance.to_string(index=False))

    # Save model and associated metadata
    model_filename = OUTPUT_DIR / f"{dataset_name}_{features_name}_{model_name}.joblib"

    model_data = {
        "model": best_model,
        "features": features_columns,
        "target": TARGET,
        "best_params": search.best_params_,
        "best_cv_mae": -search.best_score_,
        "test_r2": test_r2,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "feature_importance": importance
    }

    joblib.dump(model_data, model_filename)

    print(f"\nModel saved: {model_filename}")

    # Save cross-validation results
    cv_results = pd.DataFrame(search.cv_results_)
    cv_results.to_csv(OUTPUT_DIR / f"{dataset_name}_{features_name}_{model_name}_cv_results.csv", index=False)

    # Save feature importance
    importance.to_csv(OUTPUT_DIR / f"{dataset_name}_{features_name}_{model_name}_feature_importance.csv", index=False)

    return {
        "dataset": dataset_name,
        "features": features_name,
        "model": model_name,
        "best_cv_mae": -search.best_score_,
        "test_r2": test_r2,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "best_params": search.best_params_
    }

# ============================================================
# TRAIN ALL MODELS
# ============================================================

results = []

for dataset_name, df in datasets.items():
    for features_name, features_columns in features.items():

        # CatBoost
        catboost = CatBoostRegressor(
            loss_function="RMSE",
            verbose=False,
            random_seed=RANDOM_STATE,
            allow_writing_files=False,
            thread_count=1
        )
        result = train_and_evaluate(df, dataset_name, features_columns, features_name, "CatBoost", catboost, catboost_params)
        results.append(result)

        # Gradient Boosting
        gradient_boosting = GradientBoostingRegressor(
            loss="squared_error",
            random_state=RANDOM_STATE
        )
        result = train_and_evaluate(df, dataset_name, features_columns, features_name, "GradientBoosting", gradient_boosting, gradient_boosting_params)
        results.append(result)

# ============================================================
# SUMMARY OF RESULTS
# ============================================================

results_df = pd.DataFrame(results)
results_df = results_df[["dataset", "features", "model", "best_cv_mae", "test_r2", "test_mae", "test_rmse"]]

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

print(f"\nAll models and results saved in: {OUTPUT_DIR.resolve()}")
