import joblib
import pandas as pd
import numpy as np

# Show all rows and columns
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

# Prevent columns from wrapping onto new lines in Sublime's build panel
pd.set_option('display.width', None)

# Optional: Prevent long text inside individual cells from being cut off
pd.set_option('display.max_colwidth', None)

summary = joblib.load("analysis_summary.joblib")

print(type(summary))

for k,v in summary.items():
    print(k, "=>", v, '\n')