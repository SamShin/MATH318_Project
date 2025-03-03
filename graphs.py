
import osmnx as ox
import networkx as nx
from enum import Enum
import matplotlib.pyplot as plt
class EdgeEnum(Enum):
    """
    Enumeration of different edge types in a transportation network.

    Attributes:
        ALL: Includes all edge types.
        ALL_PUBLIC: Includes all public transportation edges.
        BIKE: Includes only bike-friendly edges.
        DRIVE: Includes edges accessible by motor vehicles.
        DRIVE_SERVICE: Includes service roads and driveways.
        WALK: Includes pedestrian-accessible edges.
    """

    ALL = "all"
    ALL_PUBLIC = "all_public"
    BIKE = "bike"
    DRIVE = "drive"
    DRIVE_SERVICE = "drive_service"
    WALK = "walk"


class Graph():
    def __init__(self, location: str, distance: int, edge_type: EdgeEnum):
        if not isinstance(edge_type, EdgeEnum):
            raise ValueError(f"Invalid edge type: {edge_type}. Must be one of {list(EdgeEnum)}")

        self._location = location
        self._g = ox.graph_from_address(location, dist = distance, network_type="drive")

    def plot_graph(self, size: tuple[int, int], node):
        fig, ax = plt.subplots(figsize = size)
        ox.plot_graph(self._g, ax=ax, node_color="red", edge_color="black", node_size=30, edge_linewidth=1)
        plt.show()

