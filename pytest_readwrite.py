import pytest
import networkx as nx
import numpy as np
import json
import pickle
import os

# Import the functions to test
from readwrite import save_network, conc_csv

# Fixture to create a sample graph
@pytest.fixture
def sample_graph():
    G = nx.Graph()
    G.add_node(1, weight=np.int8(10))
    G.add_node(2, weight=np.int8(20))
    G.add_edge(1, 2, capacity=np.int8(5))
    return G

# Fixture to create a temporary directory for file operations
@pytest.fixture
def temp_dir(tmp_path):
    return tmp_path

# Mock OdeSolution class to simulate scipy.integrate.OdeSolution
class MockOdeSolution:
    def __init__(self, t, y):
        self.t = t
        self.y = y

# Tests for save_network
def test_save_network_valid_formats(sample_graph, temp_dir):
    base_filename = str(temp_dir / "test_graph")  # Ensure string
    formats = ['gml', 'graphml', 'json', 'pkl']
    try:
        save_network(sample_graph, base_filename, *formats)
    except IOError as e:
        pytest.fail(f"save_network failed with IOError: {str(e)}")
    
    for fmt in formats:
        assert os.path.exists(f"{base_filename}.{fmt}"), f"{fmt} file was not created"

def test_save_network_invalid_format(sample_graph, temp_dir):
    base_filename = str(temp_dir / "test_graph")
    with pytest.raises(ValueError, match="Invalid formats: {'invalid'}. Supported formats:"):
        save_network(sample_graph, base_filename, 'invalid')

def test_save_network_np_int8_conversion(sample_graph, temp_dir):
    base_filename = str(temp_dir / "test_graph")
    try:
        save_network(sample_graph, base_filename, 'json')
    except IOError as e:
        pytest.fail(f"save_network failed with IOError: {str(e)}")
    
    with open(f"{base_filename}.json", "r") as f:
        data = json.load(f)
    
    # Check that node attributes are standard Python int
    for node in data['nodes']:
        assert isinstance(node['weight'], int)
        assert not isinstance(node['weight'], np.integer)
    
    # Check that edge attributes are standard Python int
    for edge in data['edges']:
        assert isinstance(edge['capacity'], int)
        assert not isinstance(edge['capacity'], np.integer)

# Tests for conc_csv
def test_conc_csv_output(temp_dir):
    # Create a mock OdeSolution object
    t = np.array([0.0, 1.0, 2.0])
    y = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).T  # Shape: (2, 3)
    sol = MockOdeSolution(t, y)
    species = ['S1', 'S2']
    csvfile = str(temp_dir / "output.csv")
    
    conc_csv(sol, species, csvfile)
    
    assert os.path.exists(csvfile)
    
    with open(csvfile, 'r') as f:
        lines = f.readlines()
    
    assert lines[0].strip() == '# time,S1,S2'  # Account for np.savetxt comment character
    assert len(lines) == 4  # Header + 3 data rows
    assert lines[1].strip() == '0.000000,1.000000,2.000000'

def test_conc_csv_empty_species(temp_dir):
    t = np.array([0.0, 1.0])
    y = np.array([[], []]).T  # Empty but valid shape
    sol = MockOdeSolution(t, y)
    species = []
    csvfile = str(temp_dir / "output.csv")
    
    with pytest.raises(ValueError, match="Species list cannot be empty"):
        conc_csv(sol, species, csvfile)