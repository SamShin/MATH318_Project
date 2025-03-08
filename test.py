#!/usr/bin/env python3
"""
GPU-Accelerated Floyd-Warshall Algorithm for Road Networks
---------------------------------------------------------
This script provides a highly optimized implementation of the Floyd-Warshall
algorithm for finding all-pairs shortest paths in road networks, leveraging
GPU acceleration via CuPy.

Optimized for:
- NVIDIA Quadro RTX 6000 GPU
- Road networks with length attributes in meters
- Integer precision for distance calculations

Usage:
    python gpu_floyd_warshall.py [options]

Options:
    --location TEXT     Location to download from OSM (default: "Seattle, Washington, USA")
    --network-type TEXT Network type: drive, bike, walk (default: drive)
    --input PATH        Input graph file (GraphML, GPICKLE, etc.) instead of OSM download
    --output PATH       Output file to save distance matrix and predecessors (default: distances.pkl)
    --weight TEXT       Edge attribute to use as weight (default: length)
    --source-node INT   Source node for path finding test (default: random)
    --target-node INT   Target node for path finding test (default: random)
    --visualize         Visualize a test path
    --int-precision     Use integer precision (meters) for distances
    --verbose           Print detailed progress information
"""

import argparse
import os
import sys
import time
import pickle
import random
from tqdm import tqdm
from datetime import datetime

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

# Check for GPU support
try:
    import cupy as cp
    HAS_GPU = cp.cuda.is_available()
except ImportError:
    HAS_GPU = False
    print("Warning: CuPy not found. Falling back to CPU implementation (much slower).")

# Try to import OSMnx for graph downloading (optional)
try:
    import osmnx as ox
    HAS_OSMNX = True
except ImportError:
    HAS_OSMNX = False
    print("Warning: OSMnx not available. You must provide an input graph file.")


def load_graph(args):
    """
    Load graph from OSM or input file

    Parameters:
    -----------
    args : argparse.Namespace
        Command line arguments

    Returns:
    --------
    G : NetworkX graph
        The loaded graph
    """
    if args.input:
        print(f"Loading graph from {args.input}")
        # Determine file format from extension
        ext = os.path.splitext(args.input)[1].lower()
        if ext == '.graphml':
            G = nx.read_graphml(args.input)
        elif ext == '.gpickle':
            G = nx.read_gpickle(args.input)
        elif ext in ['.gexf', '.gexf.gz']:
            G = nx.read_gexf(args.input)
        else:
            G = nx.read_gpickle(args.input)  # Default to pickle

        print(f"Graph loaded with {len(G.nodes)} nodes and {len(G.edges)} edges")
        return G

    elif HAS_OSMNX:
        print(f"Downloading graph for {args.location} ({args.network_type} network)")
        # Download graph from OSM
        try:
            location_polygon = ox.geocode_to_gdf(args.location)
            G = ox.graph_from_polygon(location_polygon.geometry.iloc[0],
                                    network_type=args.network_type)
            print(f"OSM graph downloaded with {len(G.nodes)} nodes and {len(G.edges)} edges")
            return G
        except Exception as e:
            print(f"Error downloading graph: {e}")
            sys.exit(1)
    else:
        print("Error: No input file specified and OSMnx is not available")
        sys.exit(1)


def prepare_graph(G, weight_attr='length', int_precision=True):
    """
    Prepare graph for Floyd-Warshall by converting to a directed graph with sequential
    integer node IDs and properly formatted edge weights

    Parameters:
    -----------
    G : NetworkX graph
        Input graph
    weight_attr : str
        Edge attribute to use as weight
    int_precision : bool
        Whether to use integer precision for distances

    Returns:
    --------
    G_prep : NetworkX graph
        Prepared graph with sequential integer node IDs
    node_map : dict
        Mapping from original node IDs to sequential integers
    reverse_map : dict
        Mapping from sequential integers back to original node IDs
    """
    print("Preparing graph for processing...")

    # Ensure the graph is directed (for consistent handling)
    if not G.is_directed():
        G = G.to_directed()

    # Check weight attribute exists
    edge_data = next(iter(G.edges(data=True)), None)[-1]
    if weight_attr not in edge_data:
        available_attrs = list(edge_data.keys())
        print(f"Warning: Weight attribute '{weight_attr}' not found in edge data.")
        print(f"Available attributes: {available_attrs}")
        if 'length' in available_attrs:
            weight_attr = 'length'
            print(f"Using 'length' as weight attribute instead.")
        else:
            print("Using default weight of 1.0 for all edges")
            # Add a default weight to all edges
            for u, v, data in G.edges(data=True):
                data[weight_attr] = 1.0

    # Create mapping between original node IDs and sequential integers
    node_map = {node: i for i, node in enumerate(G.nodes())}
    reverse_map = {i: node for node, i in node_map.items()}

    # Create a new graph with sequential integer node IDs
    G_prep = nx.relabel_nodes(G, node_map)

    # Round edge weights to integers if using integer precision
    if int_precision:
        for u, v, data in G_prep.edges(data=True):
            if weight_attr in data:
                data[weight_attr] = int(round(data[weight_attr]))

    print(f"Graph prepared with {len(G_prep.nodes)} nodes and {len(G_prep.edges)} edges")
    return G_prep, node_map, reverse_map


def get_optimized_cuda_params():
    """
    Get optimized CUDA parameters for current GPU

    Returns:
    --------
    dict : Dictionary of optimized parameters
    """
    if not HAS_GPU:
        return None

    # Default parameters
    params = {
        'block_size': 32,  # Default CUDA block size (32x32 threads per block)
        'streams': 4,      # Number of CUDA streams for overlapping operations
        'batch_k': 16      # Process this many k-iterations in a single kernel launch
    }

    # Get GPU info for better optimization
    try:
        gpu_info = cp.cuda.runtime.getDeviceProperties(cp.cuda.getDevice())
        gpu_name = gpu_info['name'].decode('utf-8')

        print(f"GPU detected: {gpu_name}")

        # Optimize for different GPU types
        if 'RTX' in gpu_name:
            if 'RTX 6000' in gpu_name or 'RTX 8000' in gpu_name:
                # Quadro RTX 6000/8000 (Turing architecture)
                params['block_size'] = 32
                params['streams'] = 4
                params['batch_k'] = 16
            elif 'A6000' in gpu_name or 'A5000' in gpu_name:
                # RTX A6000/A5000 (Ampere architecture)
                params['block_size'] = 32
                params['streams'] = 6
                params['batch_k'] = 24
            else:
                # Other RTX GPUs
                params['block_size'] = 16
                params['streams'] = 4
                params['batch_k'] = 8
        elif 'Tesla' in gpu_name or 'A100' in gpu_name or 'V100' in gpu_name:
            # Data center GPUs
            params['block_size'] = 32
            params['streams'] = 8
            params['batch_k'] = 32
        elif 'GTX' in gpu_name:
            # Consumer GPUs
            params['block_size'] = 16
            params['streams'] = 2
            params['batch_k'] = 8

    except Exception as e:
        print(f"Warning: Could not get GPU info: {e}. Using default parameters.")

    return params


def floyd_warshall_gpu(G_prep, weight_attr='length', int_precision=True, output_file=None, verbose=False):
    """
    GPU-accelerated Floyd-Warshall algorithm for finding all-pairs shortest paths

    Parameters:
    -----------
    G_prep : NetworkX graph
        Prepared graph with sequential integer node IDs
    weight_attr : str
        Edge attribute to use as weight
    int_precision : bool
        Whether to use integer precision for distances
    output_file : str or None
        Path to save distance matrix and predecessors
    verbose : bool
        Whether to print detailed progress information

    Returns:
    --------
    dist_matrix : ndarray
        Distance matrix with shortest path distances
    predecessors : ndarray
        Predecessor matrix for path reconstruction
    """
    start_time = time.time()
    n = len(G_prep.nodes)

    # Determine data type based on precision requirement
    if int_precision:
        dtype = np.int32
        max_value = np.iinfo(np.int32).max
        print("Using integer precision (meters) for distances")
    else:
        dtype = np.float32
        max_value = np.finfo(np.float32).max
        print("Using floating point precision for distances")

    # Initialize distance and predecessor matrices
    dist_matrix = np.full((n, n), max_value, dtype=dtype)
    predecessors = np.full((n, n), -1, dtype=np.int32)

    # Set diagonal to zero
    np.fill_diagonal(dist_matrix, 0)

    # Fill distance matrix with edge weights
    for u, v, data in G_prep.edges(data=True):
        if weight_attr in data:
            weight = data[weight_attr]
            if int_precision:
                weight = int(round(weight))
            dist_matrix[u, v] = weight
            # Initialize predecessor matrix
            predecessors[u, v] = u

    # Check if GPU is available
    if not HAS_GPU:
        print("Warning: GPU not available. Falling back to CPU implementation (very slow).")
        return floyd_warshall_cpu(dist_matrix, predecessors, output_file, verbose)

    # Get optimized CUDA parameters
    cuda_params = get_optimized_cuda_params()
    if verbose:
        print(f"CUDA parameters: {cuda_params}")

    # Set up GPU computation parameters
    block_size = cuda_params['block_size']
    grid_size = (n + block_size - 1) // block_size
    batch_k = cuda_params['batch_k']
    num_streams = cuda_params['streams']

    # Create CUDA kernel for Floyd-Warshall
    if int_precision:
        # Integer kernel
        kernel_code = r'''
        extern "C" __global__
        void floyd_warshall(int *dist, int *pred, int n, int k) {
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            int j = blockDim.y * blockIdx.y + threadIdx.y;

            if (i < n && j < n) {
                int ik = dist[i * n + k];
                int kj = dist[k * n + j];
                int ij = dist[i * n + j];

                // Use INT_MAX to represent infinity
                if (ik != INT_MAX && kj != INT_MAX) {
                    // Use long long for intermediate calculation to avoid overflow
                    long long new_dist = (long long)ik + (long long)kj;
                    if (new_dist < INT_MAX && new_dist < ij) {
                        dist[i * n + j] = (int)new_dist;
                        pred[i * n + j] = pred[k * n + j];
                    }
                }
            }
        }
        '''
    else:
        # Float kernel
        kernel_code = r'''
        extern "C" __global__
        void floyd_warshall(float *dist, int *pred, int n, int k) {
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            int j = blockDim.y * blockIdx.y + threadIdx.y;

            if (i < n && j < n) {
                float ik = dist[i * n + k];
                float kj = dist[k * n + j];
                float ij = dist[i * n + j];

                if (ik != INFINITY && kj != INFINITY) {
                    float new_dist = ik + kj;
                    if (new_dist < ij) {
                        dist[i * n + j] = new_dist;
                        pred[i * n + j] = pred[k * n + j];
                    }
                }
            }
        }
        '''

    # Check GPU memory
    try:
        meminfo = cp.cuda.runtime.memGetInfo()
        free_bytes = meminfo[0]
        total_bytes = meminfo[1]

        if verbose:
            print(f"GPU Memory - Free: {free_bytes / 1e9:.2f} GB, Total: {total_bytes / 1e9:.2f} GB")

        # Calculate memory requirements
        element_size = 4  # 4 bytes for both float32 and int32
        matrix_bytes = n * n * element_size
        required_bytes = 2 * matrix_bytes  # dist matrix + pred matrix

        if required_bytes > free_bytes * 0.9:  # Leave 10% margin
            print("Warning: Graph may be too large for GPU memory. Using tiled approach.")
            use_tiled = True
            tile_size = int(np.sqrt(free_bytes * 0.4 / element_size))
            tiles_count = (n + tile_size - 1) // tile_size
            if verbose:
                print(f"Using tiled approach with {tiles_count}x{tiles_count} tiles of size {tile_size}")
        else:
            use_tiled = False
            if verbose:
                print("Graph fits in GPU memory. Using direct approach.")
    except Exception as e:
        print(f"Warning: Could not check GPU memory: {e}. Assuming direct approach.")
        use_tiled = False

    # Compile kernel
    floyd_warshall_kernel = cp.RawKernel(kernel_code, 'floyd_warshall')

    # Create CUDA streams
    streams = [cp.cuda.Stream() for _ in range(num_streams)]

    # Progress tracking
    pbar = tqdm(total=n, desc="Floyd-Warshall Progress")

    if not use_tiled:
        # Direct approach - entire matrix fits in GPU memory
        # Transfer data to GPU
        dist_gpu = cp.array(dist_matrix)
        pred_gpu = cp.array(predecessors)

        # Process in batches for better GPU utilization
        for k_base in range(0, n, batch_k):
            # Process batch_size k-values or remaining ones if less
            for k_offset in range(min(batch_k, n - k_base)):
                k = k_base + k_offset
                stream_id = k_offset % num_streams

                with streams[stream_id]:
                    # Launch kernel with 2D grid
                    floyd_warshall_kernel(
                        (grid_size, grid_size),
                        (block_size, block_size),
                        (dist_gpu, pred_gpu, n, k)
                    )

            # Synchronize all streams after batch
            for stream in streams:
                stream.synchronize()

            pbar.update(min(batch_k, n - k_base))

        # Transfer results back to CPU
        dist_matrix = cp.asnumpy(dist_gpu)
        predecessors = cp.asnumpy(pred_gpu)

    else:
        # Tiled approach for large graphs
        print("Using tiled approach for large graph...")

        for k in range(n):
            # For each tile (i_tile, j_tile)
            for i_tile in range(0, n, tile_size):
                for j_tile in range(0, n, tile_size):
                    # Get tile boundaries
                    i_end = min(i_tile + tile_size, n)
                    j_end = min(j_tile + tile_size, n)

                    # Process tiles that contain the k-th row/column
                    k_row_tile = dist_matrix[:, k:k+1]
                    k_col_tile = dist_matrix[k:k+1, :]

                    # Current tile
                    tile = dist_matrix[i_tile:i_end, j_tile:j_end]
                    pred_tile = predecessors[i_tile:i_end, j_tile:j_end]

                    # Transfer to GPU
                    k_row_gpu = cp.array(k_row_tile[i_tile:i_end])
                    k_col_gpu = cp.array(k_col_tile[:, j_tile:j_end])
                    tile_gpu = cp.array(tile)
                    pred_gpu = cp.array(pred_tile)

                    # Update tile on GPU
                    for i in range(i_end - i_tile):
                        for j in range(j_end - j_tile):
                            if k_row_gpu[i, 0] != max_value and k_col_gpu[0, j] != max_value:
                                new_dist = k_row_gpu[i, 0] + k_col_gpu[0, j]
                                if new_dist < tile_gpu[i, j]:
                                    tile_gpu[i, j] = new_dist
                                    pred_gpu[i, j] = predecessors[k, j_tile + j]

                    # Copy back to CPU
                    dist_matrix[i_tile:i_end, j_tile:j_end] = cp.asnumpy(tile_gpu)
                    predecessors[i_tile:i_end, j_tile:j_end] = cp.asnumpy(pred_gpu)

            pbar.update(1)

    pbar.close()

    # Calculate elapsed time
    elapsed_time = time.time() - start_time
    print(f"Floyd-Warshall completed in {elapsed_time:.2f} seconds")

    # Save results if output file specified
    if output_file:
        with open(output_file, 'wb') as f:
            pickle.dump({
                'distances': dist_matrix,
                'predecessors': predecessors,
                'metadata': {
                    'nodes': n,
                    'int_precision': int_precision,
                    'weight_attr': weight_attr,
                    'elapsed_time': elapsed_time,
                    'timestamp': datetime.now().isoformat()
                }
            }, f)
        print(f"Results saved to {output_file}")

    return dist_matrix, predecessors


def floyd_warshall_cpu(dist_matrix, predecessors, output_file=None, verbose=False):
    """
    CPU implementation of Floyd-Warshall algorithm (fallback when GPU not available)

    Parameters:
    -----------
    dist_matrix : ndarray
        Initial distance matrix
    predecessors : ndarray
        Initial predecessor matrix
    output_file : str or None
        Path to save distance matrix and predecessors
    verbose : bool
        Whether to print detailed progress information

    Returns:
    --------
    dist_matrix : ndarray
        Updated distance matrix
    predecessors : ndarray
        Updated predecessor matrix
    """
    start_time = time.time()
    n = dist_matrix.shape[0]

    # Get data type information
    if np.issubdtype(dist_matrix.dtype, np.integer):
        int_precision = True
        max_value = np.iinfo(dist_matrix.dtype).max
    else:
        int_precision = False
        max_value = np.finfo(dist_matrix.dtype).max

    # Progress tracking
    pbar = tqdm(total=n, desc="Floyd-Warshall Progress (CPU)")

    # Main Floyd-Warshall loop
    for k in range(n):
        # Extract k-th row and column for vectorized operations
        row_k = dist_matrix[k, :]
        col_k = dist_matrix[:, k]

        # Create matrices for vectorized addition
        row_k_matrix = np.tile(row_k, (n, 1))
        col_k_matrix = np.tile(col_k.reshape(-1, 1), (1, n))

        # Calculate potential new distances
        new_dist = col_k_matrix + row_k_matrix

        # Create mask for valid updates (avoid overflow with integers)
        if int_precision:
            # Handle integer overflow
            mask1 = col_k_matrix < max_value
            mask2 = row_k_matrix < max_value
            mask = mask1 & mask2 & (new_dist < dist_matrix)
        else:
            # Simpler for floats
            mask = (col_k_matrix != max_value) & (row_k_matrix != max_value) & (new_dist < dist_matrix)

        # Update distances where new path is shorter
        dist_matrix[mask] = new_dist[mask]

        # Update predecessors for the new paths
        # Get intermediate predecessors for paths through k
        for i in range(n):
            for j in range(n):
                if mask[i, j]:
                    predecessors[i, j] = predecessors[k, j]

        pbar.update(1)

    pbar.close()

    # Calculate elapsed time
    elapsed_time = time.time() - start_time
    print(f"Floyd-Warshall (CPU) completed in {elapsed_time:.2f} seconds")

    # Save results if output file specified
    if output_file:
        with open(output_file, 'wb') as f:
            pickle.dump({
                'distances': dist_matrix,
                'predecessors': predecessors,
                'metadata': {
                    'nodes': n,
                    'int_precision': int_precision,
                    'elapsed_time': elapsed_time,
                    'timestamp': datetime.now().isoformat()
                }
            }, f)
        print(f"Results saved to {output_file}")

    return dist_matrix, predecessors


def reconstruct_path(predecessors, source, target, reverse_map=None):
    """
    Reconstruct shortest path from predecessors matrix

    Parameters:
    -----------
    predecessors : ndarray
        Predecessor matrix from Floyd-Warshall
    source : int
        Source node ID in the sequential numbering
    target : int
        Target node ID in the sequential numbering
    reverse_map : dict or None
        Mapping from sequential IDs back to original node IDs

    Returns:
    --------
    list : The shortest path as a list of node IDs
    """
    if predecessors[source, target] == -1:
        return []  # No path exists

    path = [target]
    while path[0] != source:
        path.insert(0, predecessors[source, path[0]])

    # Map back to original node IDs if mapping is provided
    if reverse_map:
        path = [reverse_map[node] for node in path]

    return path


def visualize_path(G_orig, path, source_node, target_node, reverse_map=None):
    """
    Visualize a path on the graph

    Parameters:
    -----------
    G_orig : NetworkX graph
        Original graph
    path : list
        List of node IDs representing the path
    source_node : int
        Source node ID
    target_node : int
        Target node ID
    reverse_map : dict or None
        Mapping from sequential IDs back to original node IDs
    """
    # Skip visualization if OSMnx not available
    if not HAS_OSMNX:
        print("OSMnx not available. Cannot visualize path.")
        return

    # Map sequential IDs back to original IDs if needed
    if reverse_map:
        orig_path = [reverse_map[node] for node in path]
        orig_source = reverse_map[source_node]
        orig_target = reverse_map[target_node]
    else:
        orig_path = path
        orig_source = source_node
        orig_target = target_node

    try:
        # Try using OSMnx's built-in plotting if possible
        fig, ax = ox.plot_graph_route(G_orig, orig_path, route_color='r',
                                    route_linewidth=4, node_size=30)
        plt.title(f"Shortest path from {orig_source} to {orig_target}")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"Could not use OSMnx plotting: {e}")
        print("Falling back to basic NetworkX plotting")

        # Basic NetworkX plotting
        pos = nx.spring_layout(G_orig)
        plt.figure(figsize=(12, 8))

        # Draw the graph
        nx.draw_networkx_edges(G_orig, pos, alpha=0.2)
        nx.draw_networkx_nodes(G_orig, pos, node_size=10, alpha=0.2)

        # Highlight path edges
        path_edges = list(zip(orig_path[:-1], orig_path[1:]))
        nx.draw_networkx_edges(G_orig, pos, edgelist=path_edges,
                            edge_color='r', width=2)

        # Highlight path nodes
        nx.draw_networkx_nodes(G_orig, pos, nodelist=orig_path,
                            node_color='r', node_size=50)

        # Highlight source and target
        nx.draw_networkx_nodes(G_orig, pos, nodelist=[orig_source, orig_target],
                            node_color=['g', 'b'], node_size=100)

        plt.title(f"Shortest path from {orig_source} to {orig_target}")
        plt.axis('off')
        plt.tight_layout()
        plt.show()


def main():
    """
    Main function to run the Floyd-Warshall algorithm
    """
    parser = argparse.ArgumentParser(description='GPU-Accelerated Floyd-Warshall for Road Networks')

    # Input/output options
    parser.add_argument('--location', type=str, default="Seattle, Washington, USA",
                        help='Location to download from OSM (default: Seattle)')
    parser.add_argument('--network-type', type=str, default="drive",
                        help='Network type: drive, bike, walk (default: drive)')
    parser.add_argument('--input', type=str, default=None,
                        help='Input graph file (GraphML, GPICKLE, etc.)')
    parser.add_argument('--output', type=str, default="distances.pkl",
                        help='Output file to save distance matrix and predecessors')

    # Algorithm options
    parser.add_argument('--weight', type=str, default="length",
                        help='Edge attribute to use as weight (default: length)')
    parser.add_argument('--int-precision', action='store_true',
                        help='Use integer precision (meters) for distances')

    # Testing options
    parser.add_argument('--source-node', type=int, default=None,
                        help='Source node for path finding test')
    parser.add_argument('--target-node', type=int, default=None,
                        help='Target node for path finding test')
    parser.add_argument('--visualize', action='store_true',
                        help='Visualize a test path')

    # Debug options
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed progress information')

    args = parser.parse_args()

    # Print GPU information if available
    if HAS_GPU:
        try:
            device = cp.cuda.runtime.getDeviceProperties(0)
            print("\nGPU Device Information:")
            print(f"  Device Name: {device['name'].decode('utf-8')}")
            print(f"  Compute Capability: {device['major']}.{device['minor']}")
            print(f"  Total Memory: {device['totalGlobalMem'] / (1024**3):.2f} GB")
            print()
        except Exception as e:
            print(f"Warning: Could not get GPU info: {e}")

    # 1. Load graph
    G_orig = load_graph(args)

    # 2. Prepare graph for processing
    G_prep, node_map, reverse_map = prepare_graph(G_orig, args.weight, args.int_precision)

    # 3. Run Floyd-Warshall algorithm
    dist_matrix, predecessors = floyd_warshall_gpu(
        G_prep,
        weight_attr=args.weight,
        int_precision=args.int_precision,
        output_file=args.output,
        verbose=args.verbose
    )

    # 4. Test with a path if requested
    if args.source_node is not None and args.target_node is not None:
        source = args.source_node
        target = args.target_node
    elif G_prep.number_of_nodes() > 1:
        # Pick random nodes for testing
        nodes = list(G_prep.nodes())
        source = random.choice(nodes)
        target = random.choice(nodes)
        while target == source:
            target = random.choice(nodes)
        print(f"Testing with random nodes: {source} -> {target}")
    else:
        print("Graph has too few nodes for path testing")
        return

    # Find and print path
    path = reconstruct_path(predecessors, source, target, reverse_map)
    if path:
        # Convert max value to infinity for display
        if args.int_precision:
            max_value = np.iinfo(np.int32).max
        else:
            max_value = np.finfo(np.float32).max

        distance = dist_matrix[source, target]
        if distance == max_value:
            distance_str = "∞ (no path exists)"
        else:
            distance_str = f"{distance:.1f} meters"

        print(f"\nShortest path from {source} to {target}:")
        print(f"  Distance: {distance_str}")
        print(f"  Path length: {len(path)} nodes")

        if args.verbose:
            print(f"  Path: {path}")

        # Visualize path if requested
        if args.visualize:
            visualize_path(G_orig, path, source, target, reverse_map)
    else:
        print(f"No path exists from {source} to {target}")

if __name__ == "__main__":
    main()