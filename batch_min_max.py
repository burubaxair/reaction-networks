import numpy as np
import os
from read_refined import load_crn

def calculate_entropy(yields):
    yields_sum = np.nansum(yields, axis=1, keepdims=True)
    p = np.divide(yields, yields_sum, out=np.full_like(yields, np.nan, dtype=np.float64), where=yields_sum!=0)
    entropy = -np.nansum(p * np.log(p + 1e-12), axis=1, keepdims=True)
    return entropy

def get_min_max(in_dir, ent_min, ent_max):

    for filename in os.listdir(in_dir):
        if "meta" in filename:
            print(filename)

            filebase__crn_index = filename.rsplit("_", 1)[0]
            filebase, crn_index = filebase__crn_index.rsplit('__', 1)

            meta, final_conc, yields = load_crn(in_dir, filebase, crn_index)
            print('shape', final_conc.shape, yields.shape)
            print(yields)
            ent = calculate_entropy(yields)
            ent_min_current = np.nanmin(ent)
            ent_max_current = np.nanmax(ent)
            if ent_max < ent_max_current:
                ent_max = ent_max_current
            if ent_min > ent_min_current:
                ent_min = ent_min_current

    return ent_min, ent_max

def main():

    in_dir34 = 'top1r34'
    in_dir = 'top1r'

    # in_dir34 = 'top2r34'
    # in_dir = 'top2r'

    ent_min, ent_max = np.inf, -np.inf
    ent_min, ent_max = get_min_max(in_dir34, ent_min, ent_max)
    print(in_dir34)
    print("ent_min", ent_min, "ent_max", ent_max)
    print("final")
    ent_min, ent_max = get_min_max(in_dir, ent_min, ent_max)
    print("ent_min", ent_min, "ent_max", ent_max)

if __name__ == '__main__':
    main()