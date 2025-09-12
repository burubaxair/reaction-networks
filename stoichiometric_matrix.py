import numpy as np
from itertools import combinations, permutations
import os

def generate_stoichiometric_matrix(k=10):
    """
    Generate a dense stoichiometric matrix from a predefined reaction bag,
    ensuring no duplicates and excluding both a vector and its negative.
    
    Parameters:
    k (int): Number of species nodes, must be at least 6. Default 10.
    
    Returns:
    np.ndarray: The stoichiometric matrix (dense) with dtype int8.
    """
    if k < 2:  # Check input validity
        raise ValueError("k must be at least 2") 
    
    reaction_bag = [  # Define reactions: (m, coeffs) where m is # of non-zeros, coeffs are stoichiometric coefficients
        (2, [-1, 1]),          # Reaction 1: e.g., [-1, 1] in 2 positions
        (3, [-1, -1, 1]),      # Reaction 2: e.g., [-1, -1, 1] in 3 positions
        (2, [-2, 1]),          # Reaction 3
        (4, [-1, -1, -1, 1]),  # Reaction 4
        (3, [-2, -1, 1]),      # Reaction 5
        (4, [-1, -1, 1, 1]),   # Reaction 6
        (2, [-2, 2]),          # Reaction 7
        (3, [-2, 1, 1]),       # Reaction 8
        (5, [-1, -1, -1, 1, 1]),  # Reaction 9
        (4, [-2, -1, 1, 1]),   # Reaction 10
        (3, [-2, -1, 2]),      # Reaction 11
        (4, [-1, -1, -1, 2]),  # Reaction 12
        (6, [-1, -1, -1, 1, 1, 1]),  # Reaction 13
        (4, [-2, -1, 1, 2]),   # Reaction 14
        (5, [-2, -1, 1, 1, 1]) # Reaction 15
    ]

    # Filter reaction_bag if k < 6
    if k < 6:
        reaction_bag = [r for r in reaction_bag if r[0] <= k]
    
    all_vectors = set()  # Collect all unique candidate vectors as tuples
    
    for m, coeffs in reaction_bag:  # e.g., m=2, coeffs=[-1, 1] for Reaction 1
        # Get unique permutations of coefficients to handle repeats (e.g., [-1, -1, 1] -> 3 unique: (-1, 1, -1), (-1, -1, 1), (1, -1, -1))
        unique_perms = set(permutations(coeffs))  # e.g., {(-1, 1), (1, -1)} for [-1, 1]
        
        positions = range(k) 
        
        for pos_combo in combinations(positions, m):  # e.g., (0, 3) for m=2, k=10
            for perm in unique_perms:  # e.g., perm = (-1, 1)
                vec_list = [0] * k  # Initialize: [0, 0, ..., 0] (length k)
                for i, p in enumerate(pos_combo):  # e.g., i=0, p=0; i=1, p=3
                    vec_list[p] = perm[i]  # Assign: vec_list[0]=-1, vec_list[3]=1
                all_vectors.add(tuple(vec_list))  # e.g., Add (-1, 0, 0, 1, 0, ..., 0)
    
    # Filter out one of each {v, -v} pair to avoid equivalent reactions
    final_set = set()  # Collect final unique vectors
    processed = set()  # Track vectors already handled (v or -v)
    for v_tup in all_vectors:  # e.g., v_tup = (-1, 0, 0, 1, 0, ..., 0)
        if v_tup in processed:  # Skip if already processed as v or -v
            continue
        neg_v_tup = tuple(-x for x in v_tup)  # Compute negative: e.g., (1, 0, 0, -1, 0, ..., 0)
        processed.add(v_tup)  # Mark both v and -v as done
        processed.add(neg_v_tup)
        
        # Skip zero vector (rare, not generated here)
        if all(x == 0 for x in v_tup):  # e.g., (0, 0, ..., 0) would be skipped
            continue
        
        # Choose vector with positive first non-zero for consistency
        first_idx_v = next((i for i, x in enumerate(v_tup) if x != 0), None)  # e.g., 0 for -1
        first_sign_v = v_tup[first_idx_v] if first_idx_v is not None else 0  # e.g., -1
        
        if first_sign_v > 0:  # e.g., if first non-zero is positive, keep v
            final_set.add(v_tup)  # e.g., Keep (1, 0, 0, -1, 0, ..., 0)
        elif first_sign_v < 0:  # e.g., if negative, keep -v
            final_set.add(neg_v_tup)  # e.g., Keep (1, 0, 0, -1, 0, ..., 0)
        else:  # Won't occur for non-zero vectors
            final_set.add(v_tup)  # Fallback: keep original
    
    # Convert to sorted dense matrix
    vec_list = sorted(list(final_set))  # Lexicographical sort: e.g., [(-1, 1, 0, ...), ...]
    matrix = np.array(vec_list, dtype=np.int8)  # Use int8 for [-2, -1, 0, 1, 2]
    
    return matrix

def main():
    for k in range(2,16):
        matrix = generate_stoichiometric_matrix(k=k)  

        # Print matrix statistics
        print(f"Matrix: shape {matrix.shape}, dtype {matrix.dtype}")
        density = np.count_nonzero(matrix) / matrix.size
        # print(f"Density: {density:.4f} ({100*density:.2f}%)")
        
        cwd = os.getcwd()
        stoich_mat_dir = os.path.join(cwd, 'stoichiometric_matrices')
        if not os.path.exists(stoich_mat_dir):
            os.mkdir(stoich_mat_dir)
        else:
            pass
        
        np.save(f'stoichiometric_matrices/stoichiometric_matrix_{k}.npy', matrix)
        np.savetxt(f'stoichiometric_matrices/stoichiometric_matrix_{k}.csv', matrix, delimiter=' ', fmt='%d')
        print(f"Saved to 'stoichiometric_matrix_{k}.npy', 'stoichiometric_matrix_{k}.csv'")

if __name__ == "__main__":
    main()
    