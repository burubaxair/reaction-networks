import sys
import os
import pandas as pd

pd.set_option('display.max_rows', None)    
pd.set_option('display.max_columns', None) 
pd.set_option('display.max_colwidth', None)

csv_file3 = "conc3r_a_switch_frac_graph_props.csv"
csv_file2 = "conc2r_a_switch_frac_graph_props.csv"
csv_file1 = "conc1r_a_switch_frac_graph_props.csv"

df3 = pd.read_csv(csv_file3)
df2 = pd.read_csv(csv_file2)
df1 = pd.read_csv(csv_file1)

df3 = pd.DataFrame(df3)
df2 = pd.DataFrame(df2)
df1 = pd.DataFrame(df1)


def filter_big(df):
    filtered_df = df.loc[(df['frac_sw'] > 0) & (df['n_species'] == 15) & (df['n_reactions'] == 13)]
    return filtered_df['filebase']

def print_filenames(label, file_list):
    print(label)
    for filename in file_list:
        print(filename)
    print()

big_list3 = filter_big(df3).tolist()
big_list2 = filter_big(df2).tolist()
big_list1 = filter_big(df1).tolist()

print_filenames('3 reactants', big_list3)
print_filenames('2 reactants', big_list2)
print_filenames('1 reactant', big_list1)


in1 = ['conc1r_hy_switchable_k2.csv', 
       'conc1r_hy_switchable_k3.csv',
       'conc1r_hy_switchable_k4.csv']

in2 =['conc2r_hy_switchable_k2.csv',
      'conc2r_hy_switchable_k3.csv',
      'conc2r_hy_switchable_k4.csv',
      'conc2r_hy_switchable_k5.csv',
      'conc2r_hy_switchable_k6.csv',
      'conc2r_hy_switchable_k7.csv']

in3 = ['conc3r_hy_switchable_k10.csv',
       'conc3r_hy_switchable_k3.csv',
       'conc3r_hy_switchable_k5.csv',
       'conc3r_hy_switchable_k7.csv',
       'conc3r_hy_switchable_k9.csv',
       'conc3r_hy_switchable_k2.csv',
       'conc3r_hy_switchable_k4.csv',
       'conc3r_hy_switchable_k6.csv',
       'conc3r_hy_switchable_k8.csv']
 

def save_big(in_csv, big_list):
    df_in = pd.read_csv(in_csv)
    filtered_df = df_in[df_in['filebase'].isin(big_list)]
    in_file_root, file_ext = os.path.splitext(in_csv)
    output_filename = in_file_root + '_15_13' + file_ext
    filtered_df.to_csv(output_filename, index=False)
    print(f"Filtered data successfully saved to {output_filename}")

for in_file in in1:
    save_big(in_file, big_list1)

for in_file in in2:
    save_big(in_file, big_list2)

for in_file in in3:
    save_big(in_file, big_list3)