import joblib
import pandas as pd
import numpy as np

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

paths = {
    "summary1": "1_reactant/analysis_summary.joblib",
    "summary2": "2_reactants/analysis_summary.joblib",
    "summary3": "3_reactants/analysis_summary.joblib",
}

summaries = {}

for name, path in paths.items():
    print(f"================================ Content of {path} ================================",'\n')
    summaries[name] = joblib.load(path)
    
    for key, value in summaries[name].items():
        print(f"{key}: {type(value)}")
        print(value, '\n')

    print(f"End of content of {path}","\n")