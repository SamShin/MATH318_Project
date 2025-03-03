import matplotlib.pyplot as plt
import matplotlib.animation as animation
import networkx as nx
import numpy as np
import heapq

class GraphAlgorithmVisualizer:
    def __init__(self, algorithm='dijkstra'):
        self.algorithm = algorithm
        self.G = nx.Graph()
        self.pos = {}
        self.fig, self.ax = plt.subplots(figsize=(12, 8))
        self.setup_graph()

    def setup_graph(self):
        # Create nodes with positions
        nodes = {
            'A': {'pos': (1, 5), 'label': 'Home'},
            'B': {'pos': (3, 7), 'label': 'Park'},
            'C': {'pos': (5, 6), 'label': 'Mall'},
            'D': {'pos': (2, 3), 'label': 'School'},
            'E': {'pos': (4, 2), 'label': 'Office'},
            'F': {'pos': (6, 4), 'label': 'Restaurant'},
            'G': {'pos': (8, 5), 'label': 'Market'},
            'H': {'pos': (7, 7), 'label': 'Gym'}
        }

        # Add nodes to graph
        for node, data in nodes.items():
            self.G.add_node(node, label=data['label'])
            self.pos[node] = data['pos']

        # Add edges with weights and traffic levels
        edges = [
            ('A', 'B', {'weight': 4, 'traffic': 'low'}),
            ('A', 'D', {'weight': 2, 'traffic': 'medium'}),
            ('B', 'C', {'weight': 3, 'traffic': 'high'}),
            ('B', 'H', {'weight': 8, 'traffic': 'low'}),
            ('C', 'F', {'weight': 2, 'traffic': 'medium'}),
            ('D', 'E', {'weight': 5, 'traffic': 'high'}),
            ('E', 'F', {'weight': 1, 'traffic': 'low'}),
            ('F', 'G', {'weight': 6, 'traffic': 'medium'}),
            ('H', 'G', {'weight': 4, 'traffic': 'high'})
        ]

        for u, v, data in edges:
            # Apply traffic multiplier
            traffic_multiplier = 1
            if data['traffic'] == 'medium':
                traffic_multiplier = 1.5
            elif data['traffic'] == 'high':
                traffic_multiplier = 2.5

            adjusted_weight = data['weight'] * traffic_multiplier
            self.G.add_edge(u, v, weight=adjusted_weight,
                           original_weight=data['weight'],
                           traffic=data['traffic'])

    def dijkstra(self, start, end):
        """Implementation of Dijkstra's algorithm with visualization steps"""
        steps = []
        distances = {node: float('infinity') for node in self.G.nodes()}
        distances[start] = 0
        previous = {node: None for node in self.G.nodes()}
        priority_queue = [(0, start)]
        visited = set()

        while priority_queue:
            current_distance, current_node = heapq.heappop(priority_queue)

            if current_node in visited:
                continue

            visited.add(current_node)
            steps.append({
                'current': current_node,
                'visited': visited.copy(),
                'distances': distances.copy(),
                'previous': previous.copy()
            })

            if current_node == end:
                break

            for neighbor in self.G.neighbors(current_node):
                if neighbor in visited:
                    continue

                edge_data = self.G.get_edge_data(current_node, neighbor)
                weight = edge_data['weight']
                distance = current_distance + weight

                if distance < distances[neighbor]:
                    distances[neighbor] = distance
                    previous[neighbor] = current_node
                    heapq.heappush(priority_queue, (distance, neighbor))

        # Reconstruct path
        path = []
        current = end
        while current is not None:
            path.append(current)
            current = previous[current]
        path.reverse()

        return steps, path

    def a_star(self, start, end):
        """Implementation of A* algorithm with visualization steps"""
        def heuristic(node1, node2):
            # Euclidean distance heuristic
            x1, y1 = self.pos[node1]
            x2, y2 = self.pos[node2]
            return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

        steps = []
        open_set = [(0 + heuristic(start, end), 0, start)]  # f_score, g_score, node
        closed_set = set()
        g_score = {node: float('infinity') for node in self.G.nodes()}
        g_score[start] = 0
        f_score = {node: float('infinity') for node in self.G.nodes()}
        f_score[start] = heuristic(start, end)
        previous = {node: None for node in self.G.nodes()}

        while open_set:
            _, current_g_score, current_node = heapq.heappop(open_set)

            if current_node in closed_set:
                continue

            closed_set.add(current_node)
            steps.append({
                'current': current_node,
                'visited': closed_set.copy(),
                'g_score': g_score.copy(),
                'f_score': f_score.copy(),
                'previous': previous.copy()
            })

            if current_node == end:
                break

            for neighbor in self.G.neighbors(current_node):
                if neighbor in closed_set:
                    continue

                edge_data = self.G.get_edge_data(current_node, neighbor)
                weight = edge_data['weight']
                tentative_g_score = current_g_score + weight

                if tentative_g_score < g_score[neighbor]:
                    previous[neighbor] = current_node
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + heuristic(neighbor, end)
                    heapq.heappush(open_set, (f_score[neighbor], g_score[neighbor], neighbor))

        # Reconstruct path
        path = []
        current = end
        while current is not None:
            path.append(current)
            current = previous[current]
        path.reverse()

        return steps, path

    def visualize(self, start='A', end='G'):
        """Create an animation of the algorithm's progress"""
        if self.algorithm == 'dijkstra':
            steps, path = self.dijkstra(start, end)
        else:  # A*
            steps, path = self.a_star(start, end)

        # Set up the plot
        self.ax.clear()
        self.ax.set_title(f"{self.algorithm.capitalize()} Algorithm Visualization", fontsize=16)
        self.ax.axis('off')

        # Edge colors based on traffic
        edge_colors = []
        for u, v, data in self.G.edges(data=True):
            if data['traffic'] == 'low':
                edge_colors.append('green')
            elif data['traffic'] == 'medium':
                edge_colors.append('orange')
            else:  # high
                edge_colors.append('red')

        # Draw the graph with initial settings
        nx.draw_networkx_nodes(self.G, self.pos, node_size=700, node_color='lightblue', ax=self.ax)
        nx.draw_networkx_labels(self.G, self.pos, font_size=12, ax=self.ax)
        nx.draw_networkx_edges(self.G, self.pos, width=2, edge_color=edge_colors, ax=self.ax)

        # Add edge labels (weights)
        edge_labels = {(u, v): f"{d['original_weight']}" for u, v, d in self.G.edges(data=True)}
        nx.draw_networkx_edge_labels(self.G, self.pos, edge_labels=edge_labels, font_size=10, ax=self.ax)

        # Animation function
        def update(frame):
            self.ax.clear()
            self.ax.set_title(f"{self.algorithm.capitalize()} Algorithm - Step {frame+1}/{len(steps)}", fontsize=16)
            self.ax.axis('off')

            step = steps[frame]
            current = step['current']
            visited = step['visited']

            # Node colors based on algorithm state
            node_colors = []
            for node in self.G.nodes():
                if node == start:
                    node_colors.append('lime')  # Start node
                elif node == end:
                    node_colors.append('gold')  # End node
                elif node == current:
                    node_colors.append('red')   # Current node
                elif node in visited:
                    node_colors.append('lightgray')  # Visited nodes
                else:
                    node_colors.append('lightblue')  # Unvisited nodes

            # Draw nodes
            nx.draw_networkx_nodes(self.G, self.pos, node_size=700, node_color=node_colors, ax=self.ax)
            nx.draw_networkx_labels(self.G, self.pos, font_size=12, ax=self.ax)

            # Draw edges with traffic colors
            nx.draw_networkx_edges(self.G, self.pos, width=2, edge_color=edge_colors, ax=self.ax)
            nx.draw_networkx_edge_labels(self.G, self.pos, edge_labels=edge_labels, font_size=10, ax=self.ax)

            # If we're at the last frame, draw the final path
            if frame == len(steps) - 1:
                path_edges = [(path[i], path[i+1]) for i in range(len(path)-1)]
                nx.draw_networkx_edges(self.G, self.pos, edgelist=path_edges,
                                      width=4, edge_color='blue', ax=self.ax)

                # Add distance information
                if self.algorithm == 'dijkstra':
                    total_dist = step['distances'][end]
                else:  # A*
                    total_dist = step['g_score'][end]

                self.ax.text(0.5, 0.01, f"Total Distance: {total_dist:.1f}",
                            transform=self.ax.transAxes, fontsize=14,
                            horizontalalignment='center')

            return self.ax,

        # Create animation
        ani = animation.FuncAnimation(self.fig, update, frames=len(steps), interval=1000, blit=True)
        plt.tight_layout()

        return ani

    def run(self, start='A', end='G'):
        """Run and display the visualization"""
        ani = self.visualize(start, end)
        plt.show()

# Example usage
if __name__ == "__main__":
    # Create visualizer (choose 'dijkstra' or 'a_star')
    visualizer = GraphAlgorithmVisualizer(algorithm='dijkstra')

    # Run visualization
    visualizer.run(start='A', end='G')