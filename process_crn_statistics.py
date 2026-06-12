import pandas as pd

def process_crn_statistics(stats_csv, stats34_csv, filebases):
    with open(filebases, 'r') as f:
        subset_fbs = [line.strip() for line in f if line.strip()]
    subset_df = pd.DataFrame({'filebase': subset_fbs})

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

    # Filter: Only keep filebases that were in your original .txt list
    final_df = pd.merge(subset_df, combined_csvs, on='filebase')

    total = final_df.shape[0]
    print("Total graphs:", total)
    if total == 0:
        print("No filebases from the subset were found in either CSV file.")
        return

    # Statistics 
    v_gt_0  = (final_df['n_crns_valid'] > 0).sum()
    
    sw_gt_0 = (final_df['n_switchable'] > 0).sum()
    sw_eq_0 = (final_df['n_switchable'] == 0).sum()
    
    hy_gt_0 = (final_df['n_high_yield_sw'] > 0).sum()
    hy_eq_0 = (final_df['n_high_yield_sw'] == 0).sum()

    print(f"--- Statistics (Summed Overlap, Either CSV) ---")
    print(f"Filebases from subset found in CSVs: {total}")
    print(f"n_crns_valid > 0:              {v_gt_0}")
    
    print(f"n_switchable > 0:              {sw_gt_0} ({sw_gt_0/total*100:.2f}%)")
    print(f"n_switchable == 0:             {sw_eq_0} ({sw_eq_0/total*100:.2f}%)")
    
    print(f"n_high_yield_sw > 0:           {hy_gt_0} ({hy_gt_0/total*100:.2f}%)")
    print(f"n_high_yield_sw == 0:          {hy_eq_0} ({hy_eq_0/total*100:.2f}%)")

if __name__ == "__main__":
    filebases = "processed_subset_filebases.txt"
    print("3 substrates")
    process_crn_statistics('conc3r_stats.csv', 'conc3r34_stats.csv', filebases)
    print()
    print("2 substrates")
    process_crn_statistics('conc2r_stats.csv', 'conc2r34_stats.csv', filebases)
    print()
    print("1 substrate")
    process_crn_statistics('conc1r_stats.csv', 'conc1r34_stats.csv', filebases)
    print()