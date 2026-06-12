import pandas as pd
import os
import sys

if len(sys.argv) != 2:
    print("Usage: python analyze_switchability.py csv_file")
    sys.exit(1)

csv_file = sys.argv[1]

df = pd.read_csv(csv_file)

filtered_df = df[df['switchable']]


# Select the entire row where column 'max_yield' has the maximum value
max_row = filtered_df.loc[filtered_df['max_yield'].idxmax()]

print(max_row)