import numpy as np
import pickle
import networkx as nx
from tqdm import tqdm
import cupy as cp
import time

def load_distance_matrix(filepath='shortest_paths.pkl'):
    """Load precomputed Floyd-Warshall shortest path results"""
    print(f"Loading shortest paths from {filepath}...")
    with open(filepath, 'rb') as f:
        shortest_paths = pickle.load(f)
    return shortest_paths

def load_graph(filepath='graph.pkl'):
    """Load the original graph"""
    print(f"Loading graph from {filepath}...")
    with open(filepath, 'rb') as f:
        graph = pickle.load(f)
    return graph

def load_node_mapping(filepath='node_mapping.pkl'):
    """Load node mapping dictionary"""
    print(f"Loading node mapping from {filepath}...")
    with open(filepath, 'rb') as f:
        node_mapping = pickle.load(f)
    return node_mapping

def convert_dict_to_matrix(shortest_paths, node_mapping=None):
    """Convert the dictionary of shortest paths to a distance matrix"""
    print("Converting shortest paths dict to matrix format...")

    # If no node mapping is provided, create a simple one
    if node_mapping is None:
        nodes = list(shortest_paths.keys())
        node_mapping = {nodes[i]: i for i in range(len(nodes))}

    # Get the reverse mapping (from index to node)
    reverse_mapping = {idx: node for node, idx in node_mapping.items()}

    # Get the number of nodes
    n = len(node_mapping)

    # Create a matrix filled with infinity
    matrix = np.full((n, n), np.inf, dtype=np.float32)

    # Fill the matrix with the shortest path distances
    for i in range(n):
        node_i = reverse_mapping[i]
        if node_i in shortest_paths:
            for j in range(n):
                node_j = reverse_mapping[j]
                if node_j in shortest_paths[node_i]:
                    matrix[i, j] = shortest_paths[node_i][node_j]

    # Set diagonal to zero
    np.fill_diagonal(matrix, 0)

    return matrix

def optimal_placement_greedy(dist_matrix, n, use_gpu=True):
    """
    Greedy algorithm to place n points to minimize average distance.

    Args:
        dist_matrix: Distance matrix (numpy array)
        n: Number of points to place
        use_gpu: Whether to use GPU acceleration

    Returns:
        List of indices of optimal placement nodes
    """
    print(f"Finding optimal placement for {n} points using greedy algorithm...")

    # Option to use GPU
    if use_gpu:
        xp = cp
        dist_matrix = cp.array(dist_matrix)
    else:
        xp = np

    num_nodes = dist_matrix.shape[0]
    placed = []

    # Start with the global center (node with minimum average distance to all others)
    start_time = time.time()

    # Calculate average distances for all nodes
    avg_distances = xp.mean(dist_matrix, axis=1)

    if use_gpu:
        first_center = int(cp.argmin(avg_distances).get())
    else:
        first_center = int(np.argmin(avg_distances))

    placed.append(first_center)

    print(f"First center placed at node {first_center}")
    print(f"Initial placement done in {time.time() - start_time:.2f} seconds")

    # Iteratively add points that maximize improvement
    with tqdm(total=n-1, desc="Placing points") as pbar:
        while len(placed) < n:
            iteration_start = time.time()
            best_improvement = -float('inf')
            best_node = None

            # Current min distances from placed nodes to all nodes
            if use_gpu:
                current_min_distances = cp.min(dist_matrix[placed], axis=0)
            else:
                current_min_distances = np.min(dist_matrix[placed], axis=0)

            # For each potential new node
            for node in range(num_nodes):
                if node in placed:
                    continue

                # Calculate new min distances if we add this node
                new_distances = xp.minimum(current_min_distances, dist_matrix[node])

                # Calculate improvement in average distance
                improvement = xp.sum(current_min_distances - new_distances)

                # Get the value from GPU if needed
                if use_gpu:
                    improvement_value = float(improvement.get())
                else:
                    improvement_value = float(improvement)

                if improvement_value > best_improvement:
                    best_improvement = improvement_value
                    best_node = node

            placed.append(best_node)

            iteration_time = time.time() - iteration_start
            avg_dist = 0
            if use_gpu:
                min_distances = cp.min(dist_matrix[placed], axis=0)
                avg_dist = float(cp.mean(min_distances).get())
            else:
                min_distances = np.min(dist_matrix[placed], axis=0)
                avg_dist = float(np.mean(min_distances))

            pbar.update(1)
            pbar.set_postfix({
                "Avg Dist": f"{avg_dist:.2f}",
                "Iter Time": f"{iteration_time:.2f}s",
                "New Node": best_node
            })

    if use_gpu:
        # Clear GPU memory
        del dist_matrix
        cp.get_default_memory_pool().free_all_blocks()

    return placed

def evaluate_placement(dist_matrix, placed_nodes, use_gpu=False):
    """
    Evaluate placement quality by calculating average minimum distance.

    Args:
        dist_matrix: Distance matrix (numpy array)
        placed_nodes: List of placed node indices
        use_gpu: Whether to use GPU acceleration

    Returns:
        Average minimum distance to closest placed node
    """
    if use_gpu:
        xp = cp
        dist_matrix = cp.array(dist_matrix)
    else:
        xp = np

    # Calculate minimum distance from each node to any placed node
    min_distances = xp.min(dist_matrix[placed_nodes], axis=0)

    # Calculate average minimum distance
    avg_min_distance = float(xp.mean(min_distances).get()) if use_gpu else float(np.mean(min_distances))

    if use_gpu:
        del dist_matrix
        cp.get_default_memory_pool().free_all_blocks()

    return avg_min_distance

def main():
    # Load precomputed shortest paths
    shortest_paths = load_distance_matrix()
    graph = load_graph()
    node_mapping = load_node_mapping()

    # Convert to matrix format
    dist_matrix = convert_dict_to_matrix(shortest_paths, node_mapping)

    # Find optimal placement for n=5 points (you can change this)
    n = 5
    placed_nodes = optimal_placement_greedy(dist_matrix, n, use_gpu=True)

    # Evaluate the solution
    avg_distance = evaluate_placement(dist_matrix, placed_nodes)

    # Get original node IDs
    reverse_mapping = {idx: node for node, idx in node_mapping.items()}
    placed_original_nodes = [reverse_mapping[idx] for idx in placed_nodes]

    print(f"\nOptimal placement of {n} points:")
    for i, node_idx in enumerate(placed_nodes):
        print(f"Point {i+1}: Node {node_idx} (Original ID: {placed_original_nodes[i]})")
    print(f"Average minimum distance: {avg_distance:.2f}")

    # Optionally: Visualize the placement on a map if coordinates are available

    return placed_nodes, placed_original_nodes, avg_distance

if __name__ == "__main__":
    main()