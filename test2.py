import networkx as nx
import numpy as np
import time
from tqdm import tqdm
from datetime import timedelta
import osmnx as ox
import pickle

try:
    import cupy as cp
    has_gpu = True
except ImportError:
    has_gpu = False
    print("GPU acceleration not available (CuPy not installed)")

def floyd_warshall_titan_rtx(G, weight='length', memory_limit_gb=20):
    nodes = list(G.nodes())
    n = len(nodes)
    node_idx = {nodes[i]: i for i in range(n)}

    matrix_size_bytes = n * n * 4
    max_matrices_in_memory = (memory_limit_gb * 1024**3) // matrix_size_bytes

    if max_matrices_in_memory < 3:
        batch_size = int(np.sqrt((memory_limit_gb * 1024**3) / 12))
        print(f"Graph too large for full GPU processing. Using batch size: {batch_size}")
    else:
        batch_size = n
        print(f"Full matrix fits in GPU memory. Processing entire matrix at once.")

    print(f"Initializing distance matrix of size {n}x{n} ({matrix_size_bytes / (1024**2):.2f} MB)")
    dist_matrix = np.full((n, n), np.inf, dtype=np.float32)
    np.fill_diagonal(dist_matrix, 0)

    for u, v, d in G.edges(data=True):
        dist_matrix[node_idx[u], node_idx[v]] = d.get(weight, 1)

    if batch_size == n:
        try:
            cp.cuda.set_allocator(cp.cuda.MemoryPool().malloc)
            dist_matrix_gpu = cp.array(dist_matrix)
            full_gpu_mode = True
            print("Using full GPU mode (entire matrix on GPU)")
        except cp.cuda.memory.OutOfMemoryError:
            full_gpu_mode = False
            batch_size = int(np.sqrt((memory_limit_gb * 1024**3) / 12))
            print(f"Memory allocation failed. Falling back to batch size: {batch_size}")
    else:
        full_gpu_mode = False

    start_time = time.time()
    total_iterations = n
    progress_bar = tqdm(total=total_iterations, desc="GPU Floyd-Warshall Progress")

    for k in range(n):
        k_time_start = time.time()

        if full_gpu_mode:
            k_dist = dist_matrix_gpu[:, k:k+1]

            new_dists = cp.minimum(
                dist_matrix_gpu,
                dist_matrix_gpu[:, k:k+1] + k_dist.T
            )

            dist_matrix_gpu = new_dists

            if (k+1) % 100 == 0 or k == n-1:
                dist_matrix = dist_matrix_gpu.get()
        else:
            k_dist = cp.array(dist_matrix[:, k])

            for i_start in range(0, n, batch_size):
                i_end = min(i_start + batch_size, n)

                batch_dist = cp.array(dist_matrix[i_start:i_end])

                new_dists = cp.minimum(
                    batch_dist,
                    cp.add.outer(batch_dist[:, k], k_dist)
                )

                dist_matrix[i_start:i_end] = new_dists.get()

        progress_bar.update(1)

        k_time_elapsed = time.time() - k_time_start
        total_elapsed = time.time() - start_time

        if has_gpu:
            mem_info = cp.cuda.Device().mem_info
            mem_used = mem_info[0] / (1024**3)
            mem_total = mem_info[1] / (1024**3)
            mem_percent = (mem_used / mem_total) * 100

        if k > 0:
            avg_iteration_time = total_elapsed / (k + 1)
            remaining_iterations = total_iterations - (k + 1)
            estimated_remaining = avg_iteration_time * remaining_iterations

            remaining_str = str(timedelta(seconds=int(estimated_remaining)))
            elapsed_str = str(timedelta(seconds=int(total_elapsed)))

            finite_count = np.sum(np.isfinite(dist_matrix))
            total_pairs = n * n
            percentage_finite = (finite_count / total_pairs) * 100

            progress_bar.set_postfix({
                "Elapsed": elapsed_str,
                "Remaining": remaining_str,
                "Iteration Time": f"{k_time_elapsed:.2f}s",
                "Connected Pairs": f"{percentage_finite:.2f}%",
                "GPU Mem": f"{mem_used:.1f}/{mem_total:.1f}GB ({mem_percent:.1f}%)" if has_gpu else "N/A"
            })

    progress_bar.close()

    if full_gpu_mode:
        dist_matrix = dist_matrix_gpu.get()

    dist = {nodes[i]: {nodes[j]: dist_matrix[i, j] for j in range(n)}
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

def load_results(filename='shortest_paths.pkl'):
    print(f"Loading results from {filename}...")
    try:
        with open(filename, 'rb') as f:
            result = pickle.load(f)
        print(f"Results successfully loaded from {filename}")
        return result
    except FileNotFoundError:
        print(f"File {filename} not found")
        return None
    except Exception as e:
        print(f"Error loading results: {e}")
        return None

def main():
    print("Loading graph...")

    seattle_polygon = ox.geocode_to_gdf("Seattle, Washington, USA")
    G = ox.graph_from_polygon(seattle_polygon.geometry.iloc[0], network_type="drive")
    G_proj = ox.project_graph(G, to_crs="EPSG:3857")

    node_mapping = {node: i for i, node in enumerate(G_proj.nodes())}
    G_relabeled = nx.relabel_nodes(G_proj, node_mapping)

    n_nodes = G_relabeled.number_of_nodes()
    n_edges = G_relabeled.number_of_edges()
    print(f"Graph loaded: {n_nodes} nodes, {n_edges} edges")

    density = n_edges / (n_nodes * (n_nodes - 1))
    print(f"Graph density: {density:.6f}")

    memory_limit_gb = 20

    print(f"Using optimized Floyd-Warshall for NVIDIA TITAN RTX with {memory_limit_gb}GB memory limit")
    mem_estimate = (n_nodes**2 * 4) / (1024**3)
    print(f"Estimated GPU memory usage: ~{mem_estimate:.2f} GB")

    result = floyd_warshall_titan_rtx(G_relabeled, weight='length', memory_limit_gb=memory_limit_gb)

    print("Algorithm completed successfully")

    save_results(result, 'shortest_paths_seattle.pkl')
    save_results(G_proj, 'seattle_graph.pkl')
    save_results(node_mapping, 'node_mapping.pkl')

    return result, G_proj, node_mapping

if __name__ == "__main__":
    main()