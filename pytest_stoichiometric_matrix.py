import pytest
import numpy as np
from stoichiometric_matrix import generate_stoichiometric_matrix

@pytest.mark.parametrize("k", [-5, -1, 0, 1])
def test_invalid_input(k):
    """Test that k < 2 raises ValueError."""
    with pytest.raises(ValueError, match="k must be at least 2"):
        generate_stoichiometric_matrix(k)

@pytest.mark.parametrize("k, expected_rows", [
    (2, 4),
    (3, 30),
    (4, 131),
    (5, 425),
    (6, 1135),
    (7, 2639),
    (8, 5530),
    (9, 10686),
    (10, 19350)
])
def test_matrix_shape(k, expected_rows):
    """Test the shape of the returned matrix for various k."""
    mat = generate_stoichiometric_matrix(k)
    assert mat.shape == (expected_rows, k)

def test_default_k():
    """Test the default k=10."""
    mat = generate_stoichiometric_matrix()
    assert mat.shape == (19350, 10)
    assert mat.dtype == np.int8

@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7, 8, 9, 10])
def test_dtype(k):
    """Test that the matrix dtype is int8."""
    mat = generate_stoichiometric_matrix(k)
    assert mat.dtype == np.int8

@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7, 8, 9, 10])
def test_coefficient_range(k):
    """Test that all coefficients are in [-2, 2]."""
    mat = generate_stoichiometric_matrix(k)
    assert np.all((mat >= -2) & (mat <= 2))

@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7, 8, 9, 10])
def test_no_zero_rows(k):
    """Test that there are no zero rows."""
    mat = generate_stoichiometric_matrix(k)
    assert np.all(np.sum(np.abs(mat), axis=1) > 0)

@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7, 8, 9, 10])
def test_no_duplicates(k):
    """Test that all rows are unique."""
    mat = generate_stoichiometric_matrix(k)
    unique_rows = np.unique(mat, axis=0)
    assert unique_rows.shape[0] == mat.shape[0]

@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7, 8, 9, 10])
def test_no_opposite_vectors(k):
    """Test that no vector and its negative are both present."""
    mat = generate_stoichiometric_matrix(k)
    for row in mat:
        neg_row = -row
        matches = np.all(mat == neg_row[None, :], axis=1)
        assert not np.any(matches)

# @pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7, 8, 9, 10])
# def test_lexicographical_sort(k):
#     """Test that the rows are sorted in lexicographical order."""
#     mat = generate_stoichiometric_matrix(k)
#     argsort = np.lexsort(mat.T)
#     assert np.array_equal(argsort, np.arange(mat.shape[0]))

@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7, 8, 9, 10])
def test_positive_first_nonzero(k):
    """Test that the first non-zero entry in each row is positive."""
    mat = generate_stoichiometric_matrix(k)
    for row in mat:
        nonzero_indices = np.nonzero(row)[0]
        if len(nonzero_indices) > 0:
            first_idx = nonzero_indices[0]
            assert row[first_idx] > 0
        else:
            pytest.fail("Row should not be all zeros")

def test_exact_k2():
    """Exact match test for k=2."""
    expected = np.array([
        [1, -2],
        [1, -1],
        [2, -2],
        [2, -1]
    ], dtype=np.int8)
    mat = generate_stoichiometric_matrix(2)
    assert np.array_equal(mat, expected)

def test_exact_k3():
    """Exact match test for k=3."""
    expected = np.array([
        [0, 1, -2],
        [0, 1, -1],
        [0, 2, -2],
        [0, 2, -1],
        [1, -2, -1],
        [1, -2, 0],
        [1, -2, 1],
        [1, -2, 2],
        [1, -1, -2],
        [1, -1, -1],
        [1, -1, 0],
        [1, -1, 1],
        [1, -1, 2],
        [1, 0, -2],
        [1, 0, -1],
        [1, 1, -2],
        [1, 1, -1],
        [1, 2, -2],
        [1, 2, -1],
        [2, -2, -1],
        [2, -2, 0],
        [2, -2, 1],
        [2, -1, -2],
        [2, -1, -1],
        [2, -1, 0],
        [2, -1, 1],
        [2, 0, -2],
        [2, 0, -1],
        [2, 1, -2],
        [2, 1, -1]
    ], dtype=np.int8)
    mat = generate_stoichiometric_matrix(3)
    assert np.array_equal(mat, expected)

@pytest.mark.parametrize("k", [4, 5])
def test_filtering_small_k(k):
    """Test that for k<6, only reactions with m <= k are used (indirectly via shape)."""
    mat = generate_stoichiometric_matrix(k)
    assert mat.shape[0] == {4: 131, 5: 425}[k]