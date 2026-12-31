import joblib
import pandas as pd 

model_data = joblib.load("2_substrates_features_orig_CatBoost.joblib")

model = model_data["model"]
features = model_data["features"]

# Example prediction
new_data = pd.DataFrame(
    [[10, 5, 3, 2, 1, 4, 6, 2, 3, 1, 5, 2, 4, 3, 1]],
    columns=features
)

prediction = model.predict(new_data)

print("Predicted frac_high_yield_sw:", prediction[0])