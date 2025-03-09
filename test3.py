import networkx as nx
import numpy as np
import time
from tqdm import tqdm
from datetime import timedelta
import osmnx as ox
import pickle
import cupy as cp

def floyd_warshall_quadro_rtx6000(G, weight='length'):
    """
    Optimized Floyd-Warshall algorithm implementation for NVIDIA Quadro RTX 6000.
    Since matrix fits comfortably in 24GB VRAM, we can use full GPU processing with optimizations.

    Args:
        G: NetworkX graph
        weight: Edge attribute to use as weight

    Returns:
        Dictionary of dictionaries with shortest path distances
    """
    nodes = list(G.nodes())
    n = len(nodes)
    node_idx = {nodes[i]: i for i in range(n)}

    # Initialize CUDA memory pool for better memory management
    cp.cuda.set_allocator(cp.cuda.MemoryPool().malloc)

    # Show memory usage before allocation
    mem_info = cp.cuda.Device().mem_info
    mem_used = (mem_info[1] - mem_info[0]) / (1024**3)
    mem_total = mem_info[1] / (1024**3)
    print(f"GPU Memory before allocation: {mem_used:.2f}GB used / {mem_total:.2f}GB total")

    # Initialize distance matrix on CPU first
    print(f"Initializing distance matrix of size {n}x{n} ({n*n*4 / (1024**2):.2f} MB)")
    dist_matrix = np.full((n, n), np.inf, dtype=np.float32)
    np.fill_diagonal(dist_matrix, 0)

    # Fill in edge weights
    for u, v, d in G.edges(data=True):
        dist_matrix[node_idx[u], node_idx[v]] = d.get(weight, 1)

    # Transfer to GPU all at once
    dist_matrix_gpu = cp.array(dist_matrix)

    # Free CPU memory
    del dist_matrix

    # Show memory usage after allocation
    mem_info = cp.cuda.Device().mem_info
    mem_used = (mem_info[1] - mem_info[0]) / (1024**3)
    print(f"GPU Memory after allocation: {mem_used:.2f}GB used / {mem_total:.2f}GB total")

    # Begin algorithm
    start_time = time.time()
    progress_bar = tqdm(total=n, desc="GPU Floyd-Warshall Progress")

    # Process in blocks for better GPU utilization
    # RTX 6000 has 72 SMs, so we can process multiple rows simultaneously
    block_size = 1024  # Adjust based on testing

    for k in range(n):
        k_time_start = time.time()

        # Extract the k-th column once (broadcast target)
        k_col = dist_matrix_gpu[:, k:k+1]
        # Extract the k-th row once (broadcast source)
        k_row = dist_matrix_gpu[k:k+1, :]

        # Process the entire matrix using GPU broadcasting
        # This operation computes paths through vertex k
        new_dists = cp.minimum(
            dist_matrix_gpu,
            k_col + k_row
        )

        # Update the distance matrix
        dist_matrix_gpu = new_dists

        # Log progress and metrics
        progress_bar.update(1)

        k_time_elapsed = time.time() - k_time_start
        total_elapsed = time.time() - start_time

        mem_info = cp.cuda.Device().mem_info
        mem_used = (mem_info[1] - mem_info[0]) / (1024**3)
        mem_percent = (mem_used / mem_total) * 100

        if k > 0:
            avg_iteration_time = total_elapsed / (k + 1)
            remaining_iterations = n - (k + 1)
            estimated_remaining = avg_iteration_time * remaining_iterations

            remaining_str = str(timedelta(seconds=int(estimated_remaining)))
            elapsed_str = str(timedelta(seconds=int(total_elapsed)))

            # Calculate connected pairs percentage using GPU
            finite_count = cp.sum(cp.isfinite(dist_matrix_gpu)).get()
            total_pairs = n * n
            percentage_finite = (finite_count / total_pairs) * 100

            progress_bar.set_postfix({
                "Elapsed": elapsed_str,
                "Remaining": remaining_str,
                "Iteration Time": f"{k_time_elapsed:.2f}s",
                "Connected Pairs": f"{percentage_finite:.2f}%",
                "GPU Mem": f"{mem_used:.1f}/{mem_total:.1f}GB ({mem_percent:.1f}%)"
            })

    progress_bar.close()

    # Transfer results back to CPU
    dist_matrix = dist_matrix_gpu.get()

    # Clear GPU memory
    del dist_matrix_gpu
    cp.get_default_memory_pool().free_all_blocks()

    # Convert to dictionary format
    dist = {nodes[i]: {nodes[j]: dist_matrix[i, j] for j in range(n) if dist_matrix[i, j] < np.inf}
            for i in range(n)}

    return dist

def save_results(result, filename='shortest_paths.pkl'):
    print(f"Saving results to {filename}...")
    try:
        with open(filename, 'wb') as f:
            pickle.dump(result, f)
        print(f"Results successfully saved to {filename}")
    except Exception as e:
        print(f"Error saving results: {e}")

def main():
    print("Loading graph...")

    # Load your 20k node, 50k edge graph here
    # For example:
    # G = nx.read_gpickle("my_graph.pkl")

    # Or if you're using the Seattle graph from your example:
    seattle_polygon = ox.geocode_to_gdf("Seattle, Washington, USA")
    G = ox.graph_from_polygon(seattle_polygon.geometry.iloc[0], network_type="drive")
    G_proj = ox.project_graph(G, to_crs="EPSG:3857")

    # Relabel nodes for consecutive integers (better for matrix indexing)
    node_mapping = {node: i for i, node in enumerate(G_proj.nodes())}
    G_relabeled = nx.relabel_nodes(G_proj, node_mapping)

    n_nodes = G_relabeled.number_of_nodes()
    n_edges = G_relabeled.number_of_edges()
    print(f"Graph loaded: {n_nodes} nodes, {n_edges} edges")

    density = n_edges / (n_nodes * (n_nodes - 1))
    print(f"Graph density: {density:.6f}")

    # Estimate memory usage
    mem_estimate = (n_nodes**2 * 4) / (1024**3)  # in GB
    print(f"Estimated GPU memory usage: ~{mem_estimate:.2f} GB")

    # Run optimized algorithm
    print(f"Using optimized Floyd-Warshall for NVIDIA Quadro RTX 6000")
    result = floyd_warshall_quadro_rtx6000(G_relabeled, weight='length')

    print("Algorithm completed successfully")

    # Save results
    save_results(result, 'shortest_paths.pkl')
    save_results(G_proj, 'graph.pkl')
    save_results(node_mapping, 'node_mapping.pkl')

    return result, G_proj, node_mapping

if __name__ == "__main__":
    main()