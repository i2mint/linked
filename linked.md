> built 2026-12-23 20:25 UTC from a5c3e6c (main) · linked 0.0.7. Details: build_info.json

# index.html.md

# linked

Create and transform graphs

To install:	`pip install linked`

## Graph Conversion System

The `linked.cast` module provides a unified system for converting between different graph data representations. It automatically discovers the shortest conversion path between any two formats.

### Quick Start

```python
import numpy as np
from linked import convert_graph

# Convert edge list to nodes_and_links format
edgelist = np.array([[0, 1], [1, 2], [2, 0]])
graph = convert_graph(edgelist, 'nodes_and_links')

# Convert mini-dot to NetworkX (multi-hop conversion)
minidot = "1 -> 2\n2 -> 3"
nx_graph = convert_graph(minidot, 'networkx_graph', from_kind='minidot')

# Convert vectors to graph using k-NN
vectors = np.random.rand(100, 50)
knn_graph = convert_graph(
    vectors, 
    'weighted_edgelist',
    from_kind='vectors',
    context={'n_neighbors': 15}
)
```

### Supported Formats

- **`nodes_and_links`**: JSON-style dict (D3.js compatible)
- **`edgelist`**: numpy array (n_edges, 2)
- **`weighted_edgelist`**: numpy array (n_edges, 3)
- **`minidot`**: Simple text format
- **`adjacency_matrix`**: Dense numpy array
- **`sparse_adjacency`**: scipy sparse matrix
- **`adjacency_list`**: Dict of neighbors
- **`networkx_graph`**: NetworkX Graph
- **`networkx_digraph`**: NetworkX DiGraph
- **`edges_dataframe`**: pandas DataFrame
- **`graph_dataframes`**: Dict with edges/nodes DataFrames
- **`vectors`**: numpy array → graph via k-NN

## mini_dot_to_graph_jdict

Make graphs from the (mini) dot language.

```python
>>> from linked import mini_dot_to_graph_jdict
>>> mini_dot_to_graph_jdict('''
... 1 -> 2
... 2, 3 -> 5, 6, 7
... ''')
{'nodes': [{'id': '1'},
{'id': '2'},
{'id': '5'},
{'id': '6'},
{'id': '7'},
{'id': '3'}],
'links': [{'source': '1', 'target': '2'},
{'source': '2', 'target': '5'},
{'source': '2', 'target': '6'},
{'source': '2', 'target': '7'},
{'source': '3', 'target': '5'},
{'source': '3', 'target': '6'},
{'source': '3', 'target': '7'}]}
```

## linked.datasrc.vectors

Graph construction from high-dimensional vector data for network analysis and visualization.

This module provides tools to convert point/vector data into graph data (edge lists) suitable for network analysis, visualization, and dimensionality reduction. It focuses on sparse graph construction from large datasets (50K-500K points) with high dimensionality (up to 3000+ features).

### Quick Start

```python
import numpy as np
from linked import knn_graph, mutual_knn_graph, adaptive_knn_graph

# Generate sample data
vectors = np.random.rand(1000, 128)  # 1000 points, 128 dimensions

# Build a k-NN graph
graph = knn_graph(vectors, n_neighbors=15)
print(graph.shape)  # (15000, 3) - source, target, weight

# Build a mutual k-NN graph (more robust for high dimensions)
graph = mutual_knn_graph(vectors, n_neighbors=15, ensure_connectivity="mst")

# Build an adaptive k-NN graph (UMAP-style)
graph = adaptive_knn_graph(vectors, n_neighbors=15, local_connectivity=1)
```

See more in [misc/CAST_README.md]().

### Graph Construction Methods

#### 1. k-Nearest Neighbors Graph

Connects each point to its k nearest neighbors.

```python
from linked import knn_graph

graph = knn_graph(
    vectors,
    n_neighbors=15,           # Number of neighbors per point
    metric="euclidean",       # Distance metric
    mode="distance",          # "distance" or "connectivity"
    include_self=False,       # Include self-loops
    approximate=True,         # Use approximate nearest neighbors
    n_jobs=-1                 # Parallel processing
)
```

**Output Format**: Array of shape (n_edges, 3) with columns [source, target, weight] or (n_edges, 2) for connectivity mode.

#### 2. Mutual k-Nearest Neighbors Graph

More robust for high-dimensional data. An edge exists only if both points are in each other’s k-NN.

```python
from linked import mutual_knn_graph

graph = mutual_knn_graph(
    vectors,
    n_neighbors=15,
    metric="euclidean",
    mode="distance",
    approximate=True,
    ensure_connectivity="mst",  # "none", "mst", or "nn"
    n_jobs=-1
)
```

**Connectivity Options**:

- `"none"`: May result in disconnected components
- `"mst"`: Add minimum spanning tree edges to ensure connectivity
- `"nn"`: Connect isolated vertices to their nearest neighbor

#### 3. Epsilon-Neighborhood Graph

Connects all pairs of points within a radius.

```python
from linked import epsilon_graph

graph = epsilon_graph(
    vectors,
    radius=0.5,              # Maximum distance for connections
    metric="euclidean",
    mode="distance"
)
```

#### 4. Adaptive k-NN Graph

Uses local density scaling (UMAP-style) to adaptively weight edges based on local structure.

```python
from linked import adaptive_knn_graph

graph = adaptive_knn_graph(
    vectors,
    n_neighbors=15,
    metric="euclidean",
    local_connectivity=1,    # Min strong connections per point
    bandwidth=1.0,           # Gaussian kernel bandwidth
    approximate=True
)
```

#### 5. Random Graph Generation

Generate synthetic graphs for testing and benchmarking.

```python
from linked import random_graph

# Erdos-Renyi: random edges with probability p
graph = random_graph(n_nodes=100, model="erdos_renyi", p=0.1, seed=42)

# Barabasi-Albert: preferential attachment
graph = random_graph(n_nodes=100, model="barabasi_albert", m=3, seed=42)

# Watts-Strogatz: small-world network
graph = random_graph(n_nodes=100, model="watts_strogatz", k=6, p=0.1, seed=42)

# Add random weights
graph = random_graph(n_nodes=100, model="erdos_renyi", p=0.1, weighted=True)
```

### Sklearn-Style Estimators

For integration with sklearn pipelines:

```python
from linked import KNNGraphEstimator, MutualKNNGraphEstimator

# Create estimator
estimator = KNNGraphEstimator(n_neighbors=15, approximate=True)

# Fit and transform
graph = estimator.fit_transform(vectors)
```

Available estimators:

- `KNNGraphEstimator`
- `MutualKNNGraphEstimator`
- `AdaptiveKNNGraphEstimator`

### Distance Metrics

All functions support various distance metrics via sklearn:

- `"euclidean"` (default)
- `"manhattan"`
- `"cosine"`
- `"minkowski"`
- `"chebyshev"`
- And many more from `scipy.spatial.distance`

### Performance Considerations

#### Approximate vs. Exact

For large datasets, use `approximate=True` to enable approximate nearest neighbors via pynndescent:

```python
# Fast approximate search
graph = knn_graph(vectors, n_neighbors=15, approximate=True)

# Slower exact search
graph = knn_graph(vectors, n_neighbors=15, approximate=False)
```

Approximate methods are typically 10-100x faster with 90-99% accuracy.

#### Parallel Processing

Use `n_jobs=-1` to utilize all CPU cores:

```python
graph = knn_graph(vectors, n_neighbors=15, n_jobs=-1)
```

#### Memory Management

For very large datasets (>500K points), consider:

1. Using sparse output formats
2. Processing in batches
3. Using approximate methods
4. Reducing `n_neighbors`

### Output Format

All graph construction functions return numpy arrays:

**With weights** (mode=”distance”):

```python
array([[0, 5, 0.342],    # source=0, target=5, weight=0.342
       [0, 8, 0.521],    # source=0, target=8, weight=0.521
       [1, 3, 0.234],    # source=1, target=3, weight=0.234
       ...])
```

**Without weights** (mode=”connectivity”):

```python
array([[0, 5],    # source=0, target=5
       [0, 8],    # source=0, target=8
       [1, 3],    # source=1, target=3
       ...])
```

### Integration with Visualization

Example: Use with force-directed layout:

```python
import numpy as np
from linked import adaptive_knn_graph
import networkx as nx
import matplotlib.pyplot as plt

# Build graph
vectors = np.random.rand(100, 50)
edges = adaptive_knn_graph(vectors, n_neighbors=10)

# Convert to NetworkX
G = nx.Graph()
for source, target, weight in edges:
    G.add_edge(int(source), int(target), weight=weight)

# Layout and visualize
pos = nx.spring_layout(G)
nx.draw(G, pos, node_size=50, width=0.5)
plt.show()
```

### Best Practices

1. **High-dimensional data**: Use `mutual_knn_graph` or `adaptive_knn_graph` for better structure preservation
2. **Sparse graphs**: Start with smaller `n_neighbors` (5-15) and increase if needed
3. **Connectivity**: Use `ensure_connectivity="mst"` for visualization tasks
4. **Large datasets**: Enable `approximate=True` and set appropriate `n_jobs`
5. **Distance metrics**: Choose based on your data:
   - Euclidean: General-purpose, works well for normalized data
   - Cosine: Good for high-dimensional sparse data (e.g., text embeddings)
   - Manhattan: Robust to outliers

### References

The algorithms implemented are based on recent research:

- McInnes et al. (2018): UMAP - Uniform Manifold Approximation and Projection
- Tang et al. (2016): LargeVis - Visualizing Large-scale High-dimensional Data
- Jarvis & Patrick (1973): Clustering Using a Similarity Measure Based on Shared Near Neighbors
- Belkin & Niyogi (2003): Laplacian Eigenmaps

For more details, see the included research document.


# api.html.md

# API reference

| [`linked`](_autosummary/linked.html.md#module-linked)   | Create and transform graph data.   |
|-------------------------------------------------------------------------|------------------------------------|


# _autosummary/linked.html.md

# linked

Create and transform graph data.

The linked package provides tools for creating and converting between various
graph data representations. It includes:

- Graph construction from vectors (k-NN graphs, mutual k-NN, etc.)
- Mini-dot language for simple graph specification
- Comprehensive graph format conversion using castgraph
- Support for NetworkX, pandas DataFrames, adjacency matrices, edge lists, and more

### Examples

```pycon
>>> from linked import mini_dot_to_graph_jdict
>>> mini_dot_to_graph_jdict('''
... 1 -> 2
... 2, 3 -> 5, 6, 7
... ''')
{'nodes': [{'id': '1'},
{'id': '2'},
{'id': '5'},
{'id': '6'},
{'id': '7'},
{'id': '3'}],
'links': [{'source': '1', 'target': '2'},
{'source': '2', 'target': '5'},
{'source': '2', 'target': '6'},
{'source': '2', 'target': '7'},
{'source': '3', 'target': '5'},
{'source': '3', 'target': '6'},
{'source': '3', 'target': '7'}]}
```

Graph conversion examples:

```pycon
>>> from linked import convert_graph
>>> import numpy as np
>>> # Convert edge list to nodes_and_links format
>>> edgelist = np.array([[0, 1], [1, 2]])
>>> graph = convert_graph(edgelist, 'nodes_and_links')
>>> 'nodes' in graph and 'links' in graph
True
```

```pycon
>>> # Convert mini-dot to edge list
>>> minidot = "1 -> 2\n2 -> 3"
>>> edgelist = convert_graph(minidot, 'edgelist', from_kind='minidot')
>>> len(edgelist) == 2
True
```

### Functions

| [`mini_dot_to_graph_jdict`](_autosummary/linked.html.md#linked.mini_dot_to_graph_jdict)(mini_dot, \*[, ...])       | Make a graph json dict from a mini-dot string.                      |
|-----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|
| [`knn_graph`](_autosummary/linked.html.md#linked.knn_graph)(vectors, \*[, n_neighbors, metric, ...]) | Construct a k-nearest neighbors graph from vectors.                 |
| [`mutual_knn_graph`](_autosummary/linked.html.md#linked.mutual_knn_graph)(vectors, \*[, n_neighbors, ...])  | Construct a mutual k-nearest neighbors graph.                       |
| [`adaptive_knn_graph`](_autosummary/linked.html.md#linked.adaptive_knn_graph)(vectors, \*[, ...])             | Construct k-NN graph with adaptive distance scaling (UMAP-style).   |
| [`epsilon_graph`](_autosummary/linked.html.md#linked.epsilon_graph)(vectors, \*, radius[, metric, ...])  | Construct an epsilon-neighborhood graph.                            |
| [`random_graph`](_autosummary/linked.html.md#linked.random_graph)(n_nodes, \*[, model, p, m, k, ...])   | Generate a random graph according to classical random graph models. |
| [`convert_graph`](_autosummary/linked.html.md#linked.convert_graph)(obj, to_kind[, from_kind, context])  | Convert a graph from one representation to another.                 |
| [`graph_converter`](_autosummary/linked.html.md#linked.graph_converter)(from_kind, to_kind[, context])     | Get a converter function for repeated conversions.                  |
| [`graph_kinds`](_autosummary/linked.html.md#linked.graph_kinds)()                                      | List all registered graph kinds.                                    |
| [`reachable_from_kind`](_autosummary/linked.html.md#linked.reachable_from_kind)(kind)                          | Get all graph kinds reachable from a given kind.                    |
| [`sources_for_kind`](_autosummary/linked.html.md#linked.sources_for_kind)(kind)                             | Get all graph kinds that can be converted to a given kind.          |

### linked.adaptive_knn_graph(vectors, `*`, n_neighbors=15, metric='euclidean', local_connectivity=1, bandwidth=1.0, approximate=True, n_jobs=-1)

Construct k-NN graph with adaptive distance scaling (UMAP-style).

Uses local density estimation to adaptively scale distances, ensuring each
point has at least ‘local_connectivity’ strong connections. This helps
preserve local structure in varying-density regions.

* **Parameters:**
  * **vectors** (`ndarray`) – Input data of shape (n_samples, n_features)
  * **n_neighbors** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of neighbors for each sample
  * **metric** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Distance metric
  * **local_connectivity** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Minimum number of strong local connections per point
  * **bandwidth** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Gaussian kernel bandwidth for weight computation
  * **approximate** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Use approximate nearest neighbors
  * **n_jobs** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of parallel jobs
* **Return type:**
  `ndarray`
* **Returns:**
  Graph as numpy array of shape (n_edges, 3) with adaptive weights

### Examples

```pycon
>>> vectors = np.random.rand(40, 8)
>>> graph = adaptive_knn_graph(vectors, n_neighbors=5)
>>> graph.shape[1] == 3
True
```

### linked.convert_graph(obj, to_kind, from_kind=None, context=None)

Convert a graph from one representation to another.

* **Parameters:**
  * **obj** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – The graph object to convert
  * **to_kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The target graph kind
  * **from_kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The source graph kind (auto-detected if None)
  * **context** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Additional context for the conversion (e.g., column names, field mappings)
* **Returns:**
  The converted graph object
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### Examples

```pycon
>>> minidot = "1 -> 2\n2 -> 3"
>>> graph = convert_graph(minidot, 'nodes_and_links')
>>> 'nodes' in graph and 'links' in graph
True
```

### linked.epsilon_graph(vectors, `*`, radius, metric='euclidean', mode='distance', approximate=False, n_jobs=-1)

Construct an epsilon-neighborhood graph.

Connect all pairs of points within distance radius of each other.

* **Parameters:**
  * **vectors** (`ndarray`) – Input data of shape (n_samples, n_features)
  * **radius** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Maximum distance for neighborhood
  * **metric** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Distance metric
  * **mode** ([`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'connectivity'`, `'distance'`]) – ‘connectivity’ returns binary edges, ‘distance’ returns weighted edges
  * **approximate** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Use approximate methods (not well-supported for radius queries)
  * **n_jobs** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of parallel jobs
* **Return type:**
  `ndarray`
* **Returns:**
  Graph as numpy array of shape (n_edges, 2) or (n_edges, 3)

### Examples

```pycon
>>> vectors = np.random.rand(30, 3)
>>> graph = epsilon_graph(vectors, radius=0.5)
>>> len(graph) >= 0
True
```

### linked.graph_converter(from_kind, to_kind, context=None)

Get a converter function for repeated conversions.

* **Parameters:**
  * **from_kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Source graph kind
  * **to_kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Destination graph kind
  * **context** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Context to bake into the converter
* **Returns:**
  A function that converts graphs from from_kind to to_kind
* **Return type:**
  `callable`

### Examples

```pycon
>>> to_edgelist = graph_converter('minidot', 'edgelist')
>>> edgelist = to_edgelist("1 -> 2")
```

### linked.graph_kinds()

List all registered graph kinds.

* **Returns:**
  Set of all registered graph kind identifiers
* **Return type:**
  [`set`](https://docs.python.org/3/builtins/stdtypes.html#set)

### Examples

```pycon
>>> kinds = graph_kinds()
>>> 'nodes_and_links' in kinds
True
```

### linked.knn_graph(vectors, `*`, n_neighbors=15, metric='euclidean', mode='distance', include_self=False, approximate=True, n_jobs=-1)

Construct a k-nearest neighbors graph from vectors.

Each point is connected to its k nearest neighbors. Returns sparse edge list
with optional distance weights.

* **Parameters:**
  * **vectors** (`ndarray`) – Input data of shape (n_samples, n_features)
  * **n_neighbors** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of neighbors for each sample
  * **metric** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Distance metric (euclidean, manhattan, cosine, etc.)
  * **mode** ([`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'connectivity'`, `'distance'`]) – ‘connectivity’ returns binary edges, ‘distance’ returns weighted edges
  * **include_self** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to include self-loops
  * **approximate** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Use approximate nearest neighbors for speed (requires pynndescent)
  * **n_jobs** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of parallel jobs (-1 for all cores)
* **Return type:**
  `ndarray`
* **Returns:**
  Graph as numpy array of shape (n_edges, 2) or (n_edges, 3).
  Columns are [source, target] or [source, target, weight].

### Examples

```pycon
>>> vectors = np.random.rand(100, 10)
>>> graph = knn_graph(vectors, n_neighbors=5)
>>> graph.shape[1] == 3  # source, target, weight
True
```

### linked.mini_dot_to_graph_jdict(mini_dot, `*`, field_names={'id': 'id', 'links': 'links', 'nodes': 'nodes', 'source': 'source', 'target': 'target'})

Make a graph json dict from a mini-dot string.

```pycon
>>> mini_dot_to_graph_jdict('''
... 1 -> 2
... 2, 3 -> 5, 6, 7
... ''')
{'nodes': [{'id': '1'},
{'id': '2'},
{'id': '5'},
{'id': '6'},
{'id': '7'},
{'id': '3'}],
'links': [{'source': '1', 'target': '2'},
{'source': '2', 'target': '5'},
{'source': '2', 'target': '6'},
{'source': '2', 'target': '7'},
{'source': '3', 'target': '5'},
{'source': '3', 'target': '6'},
{'source': '3', 'target': '7'}]}
```

### linked.mutual_knn_graph(vectors, `*`, n_neighbors=15, metric='euclidean', mode='distance', approximate=True, ensure_connectivity='mst', n_jobs=-1)

Construct a mutual k-nearest neighbors graph.

An edge exists between points i and j only if i is among j’s k nearest neighbors
AND j is among i’s k nearest neighbors. This symmetrization reduces hub effects
and improves local structure preservation in high dimensions.

* **Parameters:**
  * **vectors** (`ndarray`) – Input data of shape (n_samples, n_features)
  * **n_neighbors** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of neighbors for each sample
  * **metric** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Distance metric
  * **mode** ([`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'connectivity'`, `'distance'`]) – ‘connectivity’ returns binary edges, ‘distance’ returns weighted edges
  * **approximate** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Use approximate nearest neighbors for speed
  * **ensure_connectivity** ([`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'none'`, `'mst'`, `'nn'`]) – 

    Method to ensure graph connectivity
    - ’none’: May result in disconnected components
    - ’mst’: Add minimum spanning tree edges
    - ’nn’: Connect isolated vertices to their nearest neighbor
  * **n_jobs** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of parallel jobs
* **Return type:**
  `ndarray`
* **Returns:**
  Graph as numpy array of shape (n_edges, 2) or (n_edges, 3)

### Examples

```pycon
>>> vectors = np.random.rand(50, 5)
>>> graph = mutual_knn_graph(vectors, n_neighbors=5)
>>> len(graph) > 0
True
```

### linked.random_graph(n_nodes, `*`, model='erdos_renyi', p=None, m=None, k=None, weighted=False, seed=None)

Generate a random graph according to classical random graph models.

* **Parameters:**
  * **n_nodes** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of nodes in the graph
  * **model** ([`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'erdos_renyi'`, `'barabasi_albert'`, `'watts_strogatz'`]) – 

    Random graph model to use
    - ’erdos_renyi’: Each edge exists with probability p
    - ’barabasi_albert’: Preferential attachment, add m edges per new node
    - ’watts_strogatz’: Small-world, start with k-regular lattice, rewire with prob p
  * **p** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]) – Edge probability (erdos_renyi, watts_strogatz)
  * **m** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Edges per node (barabasi_albert)
  * **k** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Initial degree (watts_strogatz)
  * **weighted** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, assign random weights to edges
  * **seed** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Random seed for reproducibility
* **Return type:**
  `ndarray`
* **Returns:**
  Graph as numpy array of shape (n_edges, 2) or (n_edges, 3)

### Examples

```pycon
>>> graph = random_graph(20, model="erdos_renyi", p=0.3, seed=42)
>>> len(graph) > 0
True
```

### linked.reachable_from_kind(kind)

Get all graph kinds reachable from a given kind.

* **Parameters:**
  **kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The source graph kind
* **Returns:**
  Set of reachable graph kind identifiers
* **Return type:**
  [`set`](https://docs.python.org/3/builtins/stdtypes.html#set)

### Examples

```pycon
>>> reachable = reachable_from_kind('minidot')
>>> 'nodes_and_links' in reachable
True
```

### linked.sources_for_kind(kind)

Get all graph kinds that can be converted to a given kind.

* **Parameters:**
  **kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The target graph kind
* **Returns:**
  Set of source graph kind identifiers
* **Return type:**
  [`set`](https://docs.python.org/3/builtins/stdtypes.html#set)

### Examples

```pycon
>>> sources = sources_for_kind('edgelist')
>>> len(sources) >= 0
True
```

### Modules

| [`cast`](_autosummary/linked.cast.html.md#module-linked.cast)       | Graph representation conversion system using castgraph.          |
|--------------------------------------------------------------------------------|------------------------------------------------------------------|
| [`datasrc`](_autosummary/linked.datasrc.html.md#module-linked.datasrc) | Utils to generate graph data from properties and mini-languages. |
| [`util`](_autosummary/linked.util.html.md#module-linked.util)       | Utils                                                            |


# _autosummary/linked.cast.html.md

# linked.cast

Graph representation conversion system using castgraph.

This module provides a centralized TransformationGraph for converting between
various graph data representations. Each datasrc module registers its transformations
here, creating a unified conversion service.

## Core graph kinds

- ‘nodes_and_links’: Dict with ‘nodes’ and ‘links’ keys (standard JSON graph format)
- ‘edgelist’: numpy array of shape (n_edges, 2) with [source, target] indices
- ‘weighted_edgelist’: numpy array of shape (n_edges, 3) with [source, target, weight]
- ‘minidot’: String in mini-dot format (e.g., “1 -> 2n2, 3 -> 5”)
- ‘adjacency_matrix’: Dense numpy array of shape (n_nodes, n_nodes)
- ‘sparse_adjacency’: scipy sparse matrix
- ‘adjacency_list’: Dict mapping node indices to lists of neighbors
- ‘networkx_graph’: NetworkX Graph object
- ‘networkx_digraph’: NetworkX DiGraph object
- ‘edges_dataframe’: pandas DataFrame with source/target columns
- ‘nodes_dataframe’: pandas DataFrame with node metadata
- ‘graph_dataframes’: Dict with ‘edges’ and ‘nodes’ DataFrames

## Design

Each datasrc module should:

1. Define kind predicates (isa functions) for its graph representations
2. Register transformations to/from at least one “hub” format (typically ‘nodes_and_links’ or ‘edgelist’)
3. Use contextlib.suppress to gracefully handle missing dependencies

## Example usage

```pycon
>>> from linked.cast import graph_transformer
>>> # Convert mini-dot string to NetworkX graph
>>> minidot = "1 -> 2\n2, 3 -> 5, 6"
>>> nx_graph = graph_transformer.transform_any(minidot, 'networkx_graph')
```

```pycon
>>> # Get a transformer function for repeated conversions
>>> to_edgelist = graph_transformer.get_transformer('minidot', 'edgelist')
>>> edgelist = to_edgelist(minidot)
```

### Functions

| [`convert_graph`](_autosummary/linked.cast.html.md#linked.cast.convert_graph)(obj, to_kind[, from_kind, context])   | Convert a graph from one representation to another.         |
|------------------------------------------------------------------------------------------------------|-------------------------------------------------------------|
| [`graph_converter`](_autosummary/linked.cast.html.md#linked.cast.graph_converter)(from_kind, to_kind[, context])      | Get a converter function for repeated conversions.          |
| [`graph_kinds`](_autosummary/linked.cast.html.md#linked.cast.graph_kinds)()                                       | List all registered graph kinds.                            |
| [`reachable_from_kind`](_autosummary/linked.cast.html.md#linked.cast.reachable_from_kind)(kind)                           | Get all graph kinds reachable from a given kind.            |
| [`sources_for_kind`](_autosummary/linked.cast.html.md#linked.cast.sources_for_kind)(kind)                              | Get all graph kinds that can be converted to a given kind.  |
| [`register_kind`](_autosummary/linked.cast.html.md#linked.cast.register_kind)(kind[, isa])                          | Register a new graph kind with optional predicate.          |
| [`register_transformation`](_autosummary/linked.cast.html.md#linked.cast.register_transformation)(src_kind, dst_kind)         | Decorator to register a transformation between graph kinds. |

### linked.cast.convert_graph(obj, to_kind, from_kind=None, context=None)

Convert a graph from one representation to another.

* **Parameters:**
  * **obj** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – The graph object to convert
  * **to_kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The target graph kind
  * **from_kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The source graph kind (auto-detected if None)
  * **context** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Additional context for the conversion (e.g., column names, field mappings)
* **Returns:**
  The converted graph object
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### Examples

```pycon
>>> minidot = "1 -> 2\n2 -> 3"
>>> graph = convert_graph(minidot, 'nodes_and_links')
>>> 'nodes' in graph and 'links' in graph
True
```

### linked.cast.graph_converter(from_kind, to_kind, context=None)

Get a converter function for repeated conversions.

* **Parameters:**
  * **from_kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Source graph kind
  * **to_kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Destination graph kind
  * **context** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Context to bake into the converter
* **Returns:**
  A function that converts graphs from from_kind to to_kind
* **Return type:**
  `callable`

### Examples

```pycon
>>> to_edgelist = graph_converter('minidot', 'edgelist')
>>> edgelist = to_edgelist("1 -> 2")
```

### linked.cast.graph_kinds()

List all registered graph kinds.

* **Returns:**
  Set of all registered graph kind identifiers
* **Return type:**
  [`set`](https://docs.python.org/3/builtins/stdtypes.html#set)

### Examples

```pycon
>>> kinds = graph_kinds()
>>> 'nodes_and_links' in kinds
True
```

### linked.cast.reachable_from_kind(kind)

Get all graph kinds reachable from a given kind.

* **Parameters:**
  **kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The source graph kind
* **Returns:**
  Set of reachable graph kind identifiers
* **Return type:**
  [`set`](https://docs.python.org/3/builtins/stdtypes.html#set)

### Examples

```pycon
>>> reachable = reachable_from_kind('minidot')
>>> 'nodes_and_links' in reachable
True
```

### linked.cast.register_kind(kind, isa=None)

Register a new graph kind with optional predicate.

* **Parameters:**
  * **kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The kind identifier
  * **isa** (`callable`) – Predicate function to detect if an object is of this kind

### Examples

```pycon
>>> with suppress(Exception):
...     register_kind('my_format', lambda x: isinstance(x, MyFormat))
```

### linked.cast.register_transformation(src_kind, dst_kind, cost=1.0)

Decorator to register a transformation between graph kinds.

* **Parameters:**
  * **src_kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Source graph kind
  * **dst_kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Destination graph kind
  * **cost** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Cost of this transformation (lower = preferred)

### Examples

```pycon
>>> @register_transformation('my_format', 'edgelist')
... def my_format_to_edgelist(obj, ctx):
...     return convert_to_edgelist(obj)
```

### linked.cast.sources_for_kind(kind)

Get all graph kinds that can be converted to a given kind.

* **Parameters:**
  **kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The target graph kind
* **Returns:**
  Set of source graph kind identifiers
* **Return type:**
  [`set`](https://docs.python.org/3/builtins/stdtypes.html#set)

### Examples

```pycon
>>> sources = sources_for_kind('edgelist')
>>> len(sources) >= 0
True
```


# _autosummary/linked.datasrc.html.md

# linked.datasrc

Utils to generate graph data from properties and mini-languages.

### Modules

| [`adjacency`](_autosummary/linked.datasrc.adjacency.html.md#module-linked.datasrc.adjacency)             | Adjacency matrix and adjacency list graph representations.    |
|--------------------------------------------------------------------------------------------------------|---------------------------------------------------------------|
| [`dataframes`](_autosummary/linked.datasrc.dataframes.html.md#module-linked.datasrc.dataframes)           | Pandas DataFrame graph representations and conversions.       |
| [`edgelist`](_autosummary/linked.datasrc.edgelist.html.md#module-linked.datasrc.edgelist)               | Edge list graph representations and conversions.              |
| [`minidot`](_autosummary/linked.datasrc.minidot.html.md#module-linked.datasrc.minidot)                 | mini-dot: A very simple mini-language resembling graphviz dot |
| [`networkx_graphs`](_autosummary/linked.datasrc.networkx_graphs.html.md#module-linked.datasrc.networkx_graphs) | NetworkX graph representations and conversions.               |
| [`vectors`](_autosummary/linked.datasrc.vectors.html.md#module-linked.datasrc.vectors)                 | Graph construction from high-dimensional vector data.         |


# _autosummary/linked.datasrc.adjacency.html.md

# linked.datasrc.adjacency

Adjacency matrix and adjacency list graph representations.

Adjacency formats are classical graph representations used in algorithms and analysis.

## Kinds defined here

- ‘adjacency_matrix’: Dense numpy array (n_nodes, n_nodes)
- ‘sparse_adjacency’: scipy sparse matrix (CSR, CSC, COO, etc.)
- ‘adjacency_list’: Dict mapping node index to list of neighbor indices

## Conversions

- adjacency matrix <-> edgelist
- sparse adjacency <-> edgelist
- adjacency list <-> edgelist
- adjacency matrix <-> sparse adjacency

### Functions

| [`adjacency_list_to_edgelist`](_autosummary/linked.datasrc.adjacency.html.md#linked.datasrc.adjacency.adjacency_list_to_edgelist)(adj_list[, ctx])      | Convert adjacency list to edge list.             |
|---------------------------------------------------------------------------------------------------|--------------------------------------------------|
| [`adjacency_matrix_to_edgelist`](_autosummary/linked.datasrc.adjacency.html.md#linked.datasrc.adjacency.adjacency_matrix_to_edgelist)(adj_matrix[, ctx])  | Convert adjacency matrix to edge list.           |
| [`adjacency_matrix_to_sparse_adjacency`](_autosummary/linked.datasrc.adjacency.html.md#linked.datasrc.adjacency.adjacency_matrix_to_sparse_adjacency)(adj_matrix) | Convert dense adjacency matrix to sparse format. |
| [`edgelist_to_adjacency_list`](_autosummary/linked.datasrc.adjacency.html.md#linked.datasrc.adjacency.edgelist_to_adjacency_list)(edgelist[, ctx])      | Convert edge list to adjacency list.             |
| [`edgelist_to_adjacency_matrix`](_autosummary/linked.datasrc.adjacency.html.md#linked.datasrc.adjacency.edgelist_to_adjacency_matrix)(edgelist[, ctx])    | Convert edge list to adjacency matrix.           |
| [`edgelist_to_sparse_adjacency`](_autosummary/linked.datasrc.adjacency.html.md#linked.datasrc.adjacency.edgelist_to_sparse_adjacency)(edgelist[, ctx])    | Convert edge list to sparse adjacency matrix.    |
| [`sparse_adjacency_to_adjacency_matrix`](_autosummary/linked.datasrc.adjacency.html.md#linked.datasrc.adjacency.sparse_adjacency_to_adjacency_matrix)(sparse_adj) | Convert sparse adjacency matrix to dense format. |
| [`sparse_adjacency_to_edgelist`](_autosummary/linked.datasrc.adjacency.html.md#linked.datasrc.adjacency.sparse_adjacency_to_edgelist)(sparse_adj[, ctx])  | Convert sparse adjacency matrix to edge list.    |

### linked.datasrc.adjacency.adjacency_list_to_edgelist(adj_list, ctx=None)

Convert adjacency list to edge list.

* **Parameters:**
  * **adj_list** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Dict mapping node index to list of neighbor indices
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’include_weights’: whether edges have weights (default: False)
    - ’directed’: whether graph is directed (default: True for adj lists)
* **Returns:**
  Edge list array
* **Return type:**
  `ndarray`

### Examples

```pycon
>>> adj_list = {0: [1, 2], 1: [2], 2: []}
>>> edgelist = adjacency_list_to_edgelist(adj_list)
>>> len(edgelist) == 3
True
```

### linked.datasrc.adjacency.adjacency_matrix_to_edgelist(adj_matrix, ctx=None)

Convert adjacency matrix to edge list.

* **Parameters:**
  * **adj_matrix** (`ndarray`) – Square adjacency matrix of shape (n_nodes, n_nodes)
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’directed’: whether graph is directed (default: auto-detect from symmetry)
    - ’include_weights’: whether to include weights (default: True if non-binary)
    - ’threshold’: minimum weight to include edge (default: 0)
* **Returns:**
  Edge list array
* **Return type:**
  `ndarray`

### Examples

```pycon
>>> adj = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
>>> edgelist = adjacency_matrix_to_edgelist(adj)
>>> len(edgelist) > 0
True
```

### linked.datasrc.adjacency.adjacency_matrix_to_sparse_adjacency(adj_matrix, ctx=None)

Convert dense adjacency matrix to sparse format.

### linked.datasrc.adjacency.edgelist_to_adjacency_list(edgelist, ctx=None)

Convert edge list to adjacency list.

* **Parameters:**
  * **edgelist** (`ndarray`) – Edge list array
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’directed’: whether graph is directed (default: False)
    - ’include_weights’: store weights in adjacency list (default: auto-detect)
* **Returns:**
  Adjacency list dict
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### Examples

```pycon
>>> edgelist = np.array([[0, 1], [1, 2], [0, 2]])
>>> adj_list = edgelist_to_adjacency_list(edgelist)
>>> len(adj_list[0]) == 2
True
```

### linked.datasrc.adjacency.edgelist_to_adjacency_matrix(edgelist, ctx=None)

Convert edge list to adjacency matrix.

* **Parameters:**
  * **edgelist** (`ndarray`) – Edge list array
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’n_nodes’: number of nodes (default: max index + 1)
    - ’directed’: whether graph is directed (default: False)
    - ’dtype’: data type for matrix (default: float if weighted, int otherwise)
* **Returns:**
  Adjacency matrix
* **Return type:**
  `ndarray`

### Examples

```pycon
>>> edgelist = np.array([[0, 1], [1, 2]])
>>> adj = edgelist_to_adjacency_matrix(edgelist)
>>> adj.shape[0] == adj.shape[1]
True
```

### linked.datasrc.adjacency.edgelist_to_sparse_adjacency(edgelist, ctx=None)

Convert edge list to sparse adjacency matrix.

* **Parameters:**
  * **edgelist** (`ndarray`) – Edge list array
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’n_nodes’: number of nodes (default: max index + 1)
    - ’directed’: whether graph is directed (default: False)
    - ’format’: sparse matrix format - ‘csr’, ‘csc’, ‘coo’ (default: ‘csr’)
* **Returns:**
  Sparse adjacency matrix
* **Return type:**
  scipy.sparse matrix

### Examples

```pycon
>>> edgelist = np.array([[0, 1, 0.5], [1, 2, 0.8]])
>>> sparse_adj = edgelist_to_sparse_adjacency(edgelist)
>>> sparse_adj.shape[0] == sparse_adj.shape[1]
True
```

### linked.datasrc.adjacency.sparse_adjacency_to_adjacency_matrix(sparse_adj, ctx=None)

Convert sparse adjacency matrix to dense format.

* **Return type:**
  `ndarray`

### linked.datasrc.adjacency.sparse_adjacency_to_edgelist(sparse_adj, ctx=None)

Convert sparse adjacency matrix to edge list.

* **Parameters:**
  * **sparse_adj** (*scipy.sparse matrix*) – Sparse adjacency matrix
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Context (same as adjacency_matrix_to_edgelist)
* **Returns:**
  Edge list array
* **Return type:**
  `ndarray`

### Examples

```pycon
>>> from scipy import sparse
>>> adj = sparse.csr_matrix(([1, 1], ([0, 1], [1, 2])), shape=(3, 3))
>>> edgelist = sparse_adjacency_to_edgelist(adj)
>>> len(edgelist) > 0
True
```


# _autosummary/linked.datasrc.dataframes.html.md

# linked.datasrc.dataframes

Pandas DataFrame graph representations and conversions.

DataFrames are common in data science workflows, with edges as rows in one DataFrame
and optionally nodes as rows in another DataFrame with metadata.

## Kinds defined here

- ‘edges_dataframe’: pandas DataFrame with source/target columns
- ‘graph_dataframes’: Dict with ‘edges’ and optionally ‘nodes’ DataFrames

## Conversions

- edges DataFrame <-> edgelist
- edges DataFrame <-> nodes_and_links
- graph DataFrames <-> nodes_and_links

### Functions

| [`edgelist_to_edges_dataframe`](_autosummary/linked.datasrc.dataframes.html.md#linked.datasrc.dataframes.edgelist_to_edges_dataframe)(edgelist[, ctx])    | Convert edge list to edges DataFrame.                                    |
|--------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------|
| [`edges_dataframe_to_edgelist`](_autosummary/linked.datasrc.dataframes.html.md#linked.datasrc.dataframes.edges_dataframe_to_edgelist)(df[, ctx])          | Convert edges DataFrame to edge list.                                    |
| [`edges_dataframe_to_nodes_and_links`](_autosummary/linked.datasrc.dataframes.html.md#linked.datasrc.dataframes.edges_dataframe_to_nodes_and_links)(df[, ctx])   | Convert edges DataFrame to nodes_and_links dict.                         |
| [`graph_dataframes_to_nodes_and_links`](_autosummary/linked.datasrc.dataframes.html.md#linked.datasrc.dataframes.graph_dataframes_to_nodes_and_links)(graph_dfs)  | Convert graph DataFrames (with edges and nodes) to nodes_and_links dict. |
| [`nodes_and_links_to_edges_dataframe`](_autosummary/linked.datasrc.dataframes.html.md#linked.datasrc.dataframes.nodes_and_links_to_edges_dataframe)(...[, ctx])  | Convert nodes_and_links dict to edges DataFrame.                         |
| [`nodes_and_links_to_graph_dataframes`](_autosummary/linked.datasrc.dataframes.html.md#linked.datasrc.dataframes.nodes_and_links_to_graph_dataframes)(...[, ctx]) | Convert nodes_and_links dict to graph DataFrames.                        |

### linked.datasrc.dataframes.edgelist_to_edges_dataframe(edgelist, ctx=None)

Convert edge list to edges DataFrame.

* **Parameters:**
  * **edgelist** (`ndarray`) – Edge list array
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’source_col’: column name for source (default: ‘source’)
    - ’target_col’: column name for target (default: ‘target’)
    - ’weight_col’: column name for weight (default: ‘weight’)
    - ’node_id_map’: dict mapping indices to node ids
* **Returns:**
  Edges DataFrame
* **Return type:**
  `DataFrame`

### Examples

```pycon
>>> edgelist = np.array([[0, 1], [1, 2]])
>>> df = edgelist_to_edges_dataframe(edgelist)
>>> 'source' in df.columns and 'target' in df.columns
True
```

### linked.datasrc.dataframes.edges_dataframe_to_edgelist(df, ctx=None)

Convert edges DataFrame to edge list.

* **Parameters:**
  * **df** (`DataFrame`) – DataFrame with edge data
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’source_col’: column name for source (default: auto-detect)
    - ’target_col’: column name for target (default: auto-detect)
    - ’weight_col’: column name for weight (default: ‘weight’)
    - ’include_weights’: whether to include weights (default: auto-detect)
    - ’node_id_map’: dict mapping node ids to indices
* **Returns:**
  Edge list array
* **Return type:**
  `ndarray`

### Examples

```pycon
>>> df = pd.DataFrame({'source': [0, 1], 'target': [1, 2]})
>>> edgelist = edges_dataframe_to_edgelist(df)
>>> edgelist.shape
(2, 2)
```

### linked.datasrc.dataframes.edges_dataframe_to_nodes_and_links(df, ctx=None)

Convert edges DataFrame to nodes_and_links dict.

* **Parameters:**
  * **df** (`DataFrame`) – Edges DataFrame
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Context (same as edges_dataframe_to_edgelist)
* **Returns:**
  Dict with ‘nodes’ and ‘links’ keys
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### Examples

```pycon
>>> df = pd.DataFrame({'source': ['a', 'b'], 'target': ['b', 'c']})
>>> result = edges_dataframe_to_nodes_and_links(df)
>>> len(result['nodes']) == 3
True
```

### linked.datasrc.dataframes.graph_dataframes_to_nodes_and_links(graph_dfs, ctx=None)

Convert graph DataFrames (with edges and nodes) to nodes_and_links dict.

* **Parameters:**
  * **graph_dfs** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Dict with ‘edges’ DataFrame and optionally ‘nodes’ DataFrame
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Context (see edges_dataframe_to_nodes_and_links)
* **Returns:**
  Dict with ‘nodes’ and ‘links’ keys
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### Examples

```pycon
>>> edges_df = pd.DataFrame({'source': [0, 1], 'target': [1, 2]})
>>> nodes_df = pd.DataFrame({'id': [0, 1, 2], 'label': ['A', 'B', 'C']})
>>> graph_dfs = {'edges': edges_df, 'nodes': nodes_df}
>>> result = graph_dataframes_to_nodes_and_links(graph_dfs)
>>> len(result['nodes'])
3
```

### linked.datasrc.dataframes.nodes_and_links_to_edges_dataframe(nodes_and_links, ctx=None)

Convert nodes_and_links dict to edges DataFrame.

* **Parameters:**
  * **nodes_and_links** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Dict with ‘nodes’ and ‘links’ keys
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’source_col’: column name for source (default: ‘source’)
    - ’target_col’: column name for target (default: ‘target’)
    - ’source_field’: field name in links for source (default: ‘source’)
    - ’target_field’: field name in links for target (default: ‘target’)
* **Returns:**
  Edges DataFrame
* **Return type:**
  `DataFrame`

### Examples

```pycon
>>> data = {'nodes': [{'id': 'a'}, {'id': 'b'}], 'links': [{'source': 'a', 'target': 'b'}]}
>>> df = nodes_and_links_to_edges_dataframe(data)
>>> len(df)
1
```

### linked.datasrc.dataframes.nodes_and_links_to_graph_dataframes(nodes_and_links, ctx=None)

Convert nodes_and_links dict to graph DataFrames.

* **Parameters:**
  * **nodes_and_links** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Dict with ‘nodes’ and ‘links’ keys
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Context (see nodes_and_links_to_edges_dataframe)
* **Returns:**
  Dict with ‘edges’ and ‘nodes’ DataFrames
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### Examples

```pycon
>>> data = {'nodes': [{'id': 0}, {'id': 1}], 'links': [{'source': 0, 'target': 1}]}
>>> graph_dfs = nodes_and_links_to_graph_dataframes(data)
>>> 'edges' in graph_dfs and 'nodes' in graph_dfs
True
```


# _autosummary/linked.datasrc.edgelist.html.md

# linked.datasrc.edgelist

Edge list graph representations and conversions.

An edge list is one of the most compact graph representations, consisting of
an array of edges where each edge is [source, target] or [source, target, weight].

## Kinds defined here

- ‘edgelist’: numpy array (n_edges, 2) with integer node indices
- ‘weighted_edgelist’: numpy array (n_edges, 3) with [source, target, weight]

## Conversions

- edgelist <-> nodes_and_links
- weighted_edgelist <-> nodes_and_links
- edgelist <-> weighted_edgelist (add/remove weights)

### Functions

| [`edgelist_to_nodes_and_links`](_autosummary/linked.datasrc.edgelist.html.md#linked.datasrc.edgelist.edgelist_to_nodes_and_links)(edgelist[, ctx])     | Convert edge list to nodes_and_links dict.      |
|---------------------------------------------------------------------------------------------------|-------------------------------------------------|
| [`edgelist_to_weighted_edgelist`](_autosummary/linked.datasrc.edgelist.html.md#linked.datasrc.edgelist.edgelist_to_weighted_edgelist)(edgelist[, ctx])   | Add default weights to an unweighted edge list. |
| [`nodes_and_links_to_edgelist`](_autosummary/linked.datasrc.edgelist.html.md#linked.datasrc.edgelist.nodes_and_links_to_edgelist)(nodes_and_links)     | Convert nodes_and_links dict to edge list.      |
| [`weighted_edgelist_to_edgelist`](_autosummary/linked.datasrc.edgelist.html.md#linked.datasrc.edgelist.weighted_edgelist_to_edgelist)(weighted_edgelist) | Remove weights from a weighted edge list.       |

### linked.datasrc.edgelist.edgelist_to_nodes_and_links(edgelist, ctx=None)

Convert edge list to nodes_and_links dict.

* **Parameters:**
  * **edgelist** (`ndarray`) – Array of shape (n_edges, 2) or (n_edges, 3)
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’id_field’: field name for node id (default: ‘id’)
    - ’source_field’: field name for edge source (default: ‘source’)
    - ’target_field’: field name for edge target (default: ‘target’)
    - ’weight_field’: field name for edge weight (default: ‘weight’)
    - ’node_id_map’: dict mapping indices to node ids
* **Returns:**
  Dict with ‘nodes’ and ‘links’ keys
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### Examples

```pycon
>>> edgelist = np.array([[0, 1], [1, 2], [2, 0]])
>>> result = edgelist_to_nodes_and_links(edgelist)
>>> len(result['nodes'])
3
>>> len(result['links'])
3
```

### linked.datasrc.edgelist.edgelist_to_weighted_edgelist(edgelist, ctx=None)

Add default weights to an unweighted edge list.

* **Parameters:**
  * **edgelist** (`ndarray`) – Array of shape (n_edges, 2)
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Context with ‘default_weight’ key (default: 1.0)
* **Returns:**
  Array of shape (n_edges, 3)
* **Return type:**
  `ndarray`

### Examples

```pycon
>>> edgelist = np.array([[0, 1], [1, 2]])
>>> weighted = edgelist_to_weighted_edgelist(edgelist)
>>> weighted.shape
(2, 3)
>>> float(weighted[0, 2])
1.0
```

### linked.datasrc.edgelist.nodes_and_links_to_edgelist(nodes_and_links, ctx=None)

Convert nodes_and_links dict to edge list.

* **Parameters:**
  * **nodes_and_links** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Dict with ‘nodes’ and ‘links’ keys
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’id_field’: field name for node id (default: ‘id’)
    - ’source_field’: field name for edge source (default: ‘source’)
    - ’target_field’: field name for edge target (default: ‘target’)
    - ’weight_field’: field name for edge weight (default: ‘weight’)
    - ’include_weights’: whether to include weights if present (default: False)
* **Returns:**
  Edge list array of shape (n_edges, 2) or (n_edges, 3)
* **Return type:**
  `ndarray`

### Examples

```pycon
>>> graph = {'nodes': [{'id': '0'}, {'id': '1'}], 'links': [{'source': '0', 'target': '1'}]}
>>> edgelist = nodes_and_links_to_edgelist(graph)
>>> edgelist.shape
(1, 2)
```

### linked.datasrc.edgelist.weighted_edgelist_to_edgelist(weighted_edgelist, ctx=None)

Remove weights from a weighted edge list.

* **Parameters:**
  * **weighted_edgelist** (`ndarray`) – Array of shape (n_edges, 3)
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Not used
* **Returns:**
  Array of shape (n_edges, 2)
* **Return type:**
  `ndarray`

### Examples

```pycon
>>> weighted = np.array([[0, 1, 0.5], [1, 2, 0.8]])
>>> edgelist = weighted_edgelist_to_edgelist(weighted)
>>> edgelist.shape
(2, 2)
```


# _autosummary/linked.datasrc.minidot.html.md

# linked.datasrc.minidot

mini-dot: A very simple mini-language resembling graphviz dot

### Functions

| `iterize`(func)                                                                               |                                                |
|-----------------------------------------------------------------------------------------------|------------------------------------------------|
| [`mini_dot_to_graph_jdict`](_autosummary/linked.datasrc.minidot.html.md#linked.datasrc.minidot.mini_dot_to_graph_jdict)(mini_dot, \*[, ...]) | Make a graph json dict from a mini-dot string. |
| `source_target_pairs_to_graph_jdict`(...[, ...])                                              |                                                |

### linked.datasrc.minidot.extract_nodes(string, pos=0, endpos=9223372036854775807)

Return a list of all non-overlapping matches of pattern in string.

### linked.datasrc.minidot.mini_dot_to_graph_jdict(mini_dot, `*`, field_names={'id': 'id', 'links': 'links', 'nodes': 'nodes', 'source': 'source', 'target': 'target'})

Make a graph json dict from a mini-dot string.

```pycon
>>> mini_dot_to_graph_jdict('''
... 1 -> 2
... 2, 3 -> 5, 6, 7
... ''')
{'nodes': [{'id': '1'},
{'id': '2'},
{'id': '5'},
{'id': '6'},
{'id': '7'},
{'id': '3'}],
'links': [{'source': '1', 'target': '2'},
{'source': '2', 'target': '5'},
{'source': '2', 'target': '6'},
{'source': '2', 'target': '7'},
{'source': '3', 'target': '5'},
{'source': '3', 'target': '6'},
{'source': '3', 'target': '7'}]}
```


# _autosummary/linked.datasrc.networkx_graphs.html.md

# linked.datasrc.networkx_graphs

NetworkX graph representations and conversions.

NetworkX is one of the most popular Python graph libraries, supporting both
undirected (Graph) and directed (DiGraph) graphs with extensive algorithms.

## Kinds defined here

- ‘networkx_graph’: networkx.Graph (undirected)
- ‘networkx_digraph’: networkx.DiGraph (directed)

## Conversions

- networkx graphs <-> edgelist
- networkx graphs <-> nodes_and_links

### Functions

| [`edgelist_to_networkx_digraph`](_autosummary/linked.datasrc.networkx_graphs.html.md#linked.datasrc.networkx_graphs.edgelist_to_networkx_digraph)(edgelist[, ctx])   | Convert edge list to NetworkX directed graph.              |
|--------------------------------------------------------------------------------------------------|------------------------------------------------------------|
| [`edgelist_to_networkx_graph`](_autosummary/linked.datasrc.networkx_graphs.html.md#linked.datasrc.networkx_graphs.edgelist_to_networkx_graph)(edgelist[, ctx])     | Convert edge list to NetworkX undirected graph.            |
| [`networkx_to_edgelist`](_autosummary/linked.datasrc.networkx_graphs.html.md#linked.datasrc.networkx_graphs.networkx_to_edgelist)(graph[, ctx])              | Convert NetworkX graph to edge list.                       |
| [`networkx_to_nodes_and_links`](_autosummary/linked.datasrc.networkx_graphs.html.md#linked.datasrc.networkx_graphs.networkx_to_nodes_and_links)(graph[, ctx])       | Convert NetworkX graph to nodes_and_links dict.            |
| [`nodes_and_links_to_networkx_digraph`](_autosummary/linked.datasrc.networkx_graphs.html.md#linked.datasrc.networkx_graphs.nodes_and_links_to_networkx_digraph)(...[, ctx]) | Convert nodes_and_links dict to NetworkX directed graph.   |
| [`nodes_and_links_to_networkx_graph`](_autosummary/linked.datasrc.networkx_graphs.html.md#linked.datasrc.networkx_graphs.nodes_and_links_to_networkx_graph)(...[, ctx])   | Convert nodes_and_links dict to NetworkX undirected graph. |

### linked.datasrc.networkx_graphs.edgelist_to_networkx_digraph(edgelist, ctx=None)

Convert edge list to NetworkX directed graph.

* **Parameters:**
  * **edgelist** (`ndarray`) – Edge list array
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Context (same as edgelist_to_networkx_graph)
* **Returns:**
  NetworkX directed graph
* **Return type:**
  `DiGraph`

### Examples

```pycon
>>> edgelist = np.array([[0, 1], [1, 2]])
>>> G = edgelist_to_networkx_digraph(edgelist)
>>> G.is_directed()
True
```

### linked.datasrc.networkx_graphs.edgelist_to_networkx_graph(edgelist, ctx=None)

Convert edge list to NetworkX undirected graph.

* **Parameters:**
  * **edgelist** (`ndarray`) – Edge list array of shape (n_edges, 2) or (n_edges, 3)
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’weight_attr’: attribute name for edge weight (default: ‘weight’)
    - ’node_id_map’: dict mapping indices to node ids
* **Returns:**
  NetworkX undirected graph
* **Return type:**
  `Graph`

### Examples

```pycon
>>> edgelist = np.array([[0, 1], [1, 2]])
>>> G = edgelist_to_networkx_graph(edgelist)
>>> G.number_of_nodes()
3
```

### linked.datasrc.networkx_graphs.networkx_to_edgelist(graph, ctx=None)

Convert NetworkX graph to edge list.

* **Parameters:**
  * **graph** (`Graph`) – NetworkX graph object
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’weight_attr’: attribute name for edge weight (default: ‘weight’)
    - ’include_weights’: whether to include weights (default: auto-detect)
* **Returns:**
  Edge list array
* **Return type:**
  `ndarray`

### Examples

```pycon
>>> G = nx.Graph()
>>> G.add_edges_from([(0, 1), (1, 2)])
>>> edgelist = networkx_to_edgelist(G)
>>> edgelist.shape[0] == 2
True
```

### linked.datasrc.networkx_graphs.networkx_to_nodes_and_links(graph, ctx=None)

Convert NetworkX graph to nodes_and_links dict.

* **Parameters:**
  * **graph** (`Graph`) – NetworkX graph
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – 

    Context with optional keys:
    - ’id_field’: field name for node id (default: ‘id’)
    - ’source_field’: field name for edge source (default: ‘source’)
    - ’target_field’: field name for edge target (default: ‘target’)
    - ’weight_field’: field name for edge weight (default: ‘weight’)
    - ’weight_attr’: NetworkX attribute for weight (default: ‘weight’)
    - ’include_node_attrs’: whether to include node attributes (default: True)
    - ’include_edge_attrs’: whether to include edge attributes (default: True)
* **Returns:**
  Dict with ‘nodes’ and ‘links’ keys
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### Examples

```pycon
>>> G = nx.Graph()
>>> G.add_edges_from([(0, 1), (1, 2)])
>>> result = networkx_to_nodes_and_links(G)
>>> len(result['nodes']) == 3
True
```

### linked.datasrc.networkx_graphs.nodes_and_links_to_networkx_digraph(nodes_and_links, ctx=None)

Convert nodes_and_links dict to NetworkX directed graph.

Same as nodes_and_links_to_networkx_graph but returns DiGraph.

### Examples

```pycon
>>> data = {'nodes': [{'id': '0'}, {'id': '1'}], 'links': [{'source': '0', 'target': '1'}]}
>>> G = nodes_and_links_to_networkx_digraph(data)
>>> G.is_directed()
True
>>> list(G.edges)
[('0', '1')]
```

* **Return type:**
  `DiGraph`

### linked.datasrc.networkx_graphs.nodes_and_links_to_networkx_graph(nodes_and_links, ctx=None)

Convert nodes_and_links dict to NetworkX undirected graph.

* **Parameters:**
  * **nodes_and_links** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Dict with ‘nodes’ and ‘links’ keys
  * **ctx** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Context (see networkx_to_nodes_and_links)
* **Returns:**
  NetworkX undirected graph
* **Return type:**
  `Graph`

### Examples

```pycon
>>> data = {'nodes': [{'id': '0'}, {'id': '1'}], 'links': [{'source': '0', 'target': '1'}]}
>>> G = nodes_and_links_to_networkx_graph(data)
>>> G.number_of_edges()
1
```


# _autosummary/linked.datasrc.vectors.html.md

# linked.datasrc.vectors

Graph construction from high-dimensional vector data.

This module provides tools to convert point/vector data into graph data (links/edges)
suitable for network analysis and visualization. Focus is on sparse graph construction
from large datasets (50K-500K points) with high dimensionality (up to 3000+ dimensions).

### Functions

| [`adaptive_knn_graph`](_autosummary/linked.datasrc.vectors.html.md#linked.datasrc.vectors.adaptive_knn_graph)(vectors, \*[, ...])             | Construct k-NN graph with adaptive distance scaling (UMAP-style).   |
|-----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|
| [`epsilon_graph`](_autosummary/linked.datasrc.vectors.html.md#linked.datasrc.vectors.epsilon_graph)(vectors, \*, radius[, metric, ...])  | Construct an epsilon-neighborhood graph.                            |
| [`knn_graph`](_autosummary/linked.datasrc.vectors.html.md#linked.datasrc.vectors.knn_graph)(vectors, \*[, n_neighbors, metric, ...]) | Construct a k-nearest neighbors graph from vectors.                 |
| [`mutual_knn_graph`](_autosummary/linked.datasrc.vectors.html.md#linked.datasrc.vectors.mutual_knn_graph)(vectors, \*[, n_neighbors, ...])  | Construct a mutual k-nearest neighbors graph.                       |
| [`random_graph`](_autosummary/linked.datasrc.vectors.html.md#linked.datasrc.vectors.random_graph)(n_nodes, \*[, model, p, m, k, ...])   | Generate a random graph according to classical random graph models. |

### Classes

| [`AdaptiveKNNGraphEstimator`](_autosummary/linked.datasrc.vectors.html.md#linked.datasrc.vectors.AdaptiveKNNGraphEstimator)([n_neighbors, ...])   | Sklearn-style estimator for adaptive k-NN graph construction.   |
|--------------------------------------------------------------------------------------------------|-----------------------------------------------------------------|
| [`KNNGraphEstimator`](_autosummary/linked.datasrc.vectors.html.md#linked.datasrc.vectors.KNNGraphEstimator)([n_neighbors, metric, ...])   | Sklearn-style estimator for k-NN graph construction.            |
| [`MutualKNNGraphEstimator`](_autosummary/linked.datasrc.vectors.html.md#linked.datasrc.vectors.MutualKNNGraphEstimator)([n_neighbors, ...])     | Sklearn-style estimator for mutual k-NN graph construction.     |

### *class* linked.datasrc.vectors.AdaptiveKNNGraphEstimator(n_neighbors=15, metric='euclidean', local_connectivity=1, bandwidth=1.0, approximate=True, n_jobs=-1)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Sklearn-style estimator for adaptive k-NN graph construction.

### Examples

```pycon
>>> estimator = AdaptiveKNNGraphEstimator(n_neighbors=5)
>>> vectors = np.random.rand(25, 6)
>>> graph = estimator.fit_transform(vectors)
>>> graph.shape[1] == 3
True
```

#### fit_transform(X)

Fit and transform in one step.

* **Return type:**
  `ndarray`

### *class* linked.datasrc.vectors.KNNGraphEstimator(n_neighbors=15, metric='euclidean', mode='distance', include_self=False, approximate=True, n_jobs=-1)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Sklearn-style estimator for k-NN graph construction.

### Examples

```pycon
>>> estimator = KNNGraphEstimator(n_neighbors=5)
>>> vectors = np.random.rand(50, 10)
>>> graph = estimator.fit_transform(vectors)
>>> graph.shape[1] in [2, 3]
True
```

#### fit_transform(X)

Fit and transform in one step.

* **Return type:**
  `ndarray`

### *class* linked.datasrc.vectors.MutualKNNGraphEstimator(n_neighbors=15, metric='euclidean', mode='distance', approximate=True, ensure_connectivity='mst', n_jobs=-1)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Sklearn-style estimator for mutual k-NN graph construction.

### Examples

```pycon
>>> estimator = MutualKNNGraphEstimator(n_neighbors=5)
>>> vectors = np.random.rand(30, 8)
>>> graph = estimator.fit_transform(vectors)
>>> len(graph) >= 0
True
```

#### fit_transform(X)

Fit and transform in one step.

* **Return type:**
  `ndarray`

### linked.datasrc.vectors.adaptive_knn_graph(vectors, `*`, n_neighbors=15, metric='euclidean', local_connectivity=1, bandwidth=1.0, approximate=True, n_jobs=-1)

Construct k-NN graph with adaptive distance scaling (UMAP-style).

Uses local density estimation to adaptively scale distances, ensuring each
point has at least ‘local_connectivity’ strong connections. This helps
preserve local structure in varying-density regions.

* **Parameters:**
  * **vectors** (`ndarray`) – Input data of shape (n_samples, n_features)
  * **n_neighbors** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of neighbors for each sample
  * **metric** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Distance metric
  * **local_connectivity** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Minimum number of strong local connections per point
  * **bandwidth** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Gaussian kernel bandwidth for weight computation
  * **approximate** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Use approximate nearest neighbors
  * **n_jobs** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of parallel jobs
* **Return type:**
  `ndarray`
* **Returns:**
  Graph as numpy array of shape (n_edges, 3) with adaptive weights

### Examples

```pycon
>>> vectors = np.random.rand(40, 8)
>>> graph = adaptive_knn_graph(vectors, n_neighbors=5)
>>> graph.shape[1] == 3
True
```

### linked.datasrc.vectors.epsilon_graph(vectors, `*`, radius, metric='euclidean', mode='distance', approximate=False, n_jobs=-1)

Construct an epsilon-neighborhood graph.

Connect all pairs of points within distance radius of each other.

* **Parameters:**
  * **vectors** (`ndarray`) – Input data of shape (n_samples, n_features)
  * **radius** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Maximum distance for neighborhood
  * **metric** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Distance metric
  * **mode** ([`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'connectivity'`, `'distance'`]) – ‘connectivity’ returns binary edges, ‘distance’ returns weighted edges
  * **approximate** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Use approximate methods (not well-supported for radius queries)
  * **n_jobs** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of parallel jobs
* **Return type:**
  `ndarray`
* **Returns:**
  Graph as numpy array of shape (n_edges, 2) or (n_edges, 3)

### Examples

```pycon
>>> vectors = np.random.rand(30, 3)
>>> graph = epsilon_graph(vectors, radius=0.5)
>>> len(graph) >= 0
True
```

### linked.datasrc.vectors.knn_graph(vectors, `*`, n_neighbors=15, metric='euclidean', mode='distance', include_self=False, approximate=True, n_jobs=-1)

Construct a k-nearest neighbors graph from vectors.

Each point is connected to its k nearest neighbors. Returns sparse edge list
with optional distance weights.

* **Parameters:**
  * **vectors** (`ndarray`) – Input data of shape (n_samples, n_features)
  * **n_neighbors** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of neighbors for each sample
  * **metric** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Distance metric (euclidean, manhattan, cosine, etc.)
  * **mode** ([`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'connectivity'`, `'distance'`]) – ‘connectivity’ returns binary edges, ‘distance’ returns weighted edges
  * **include_self** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to include self-loops
  * **approximate** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Use approximate nearest neighbors for speed (requires pynndescent)
  * **n_jobs** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of parallel jobs (-1 for all cores)
* **Return type:**
  `ndarray`
* **Returns:**
  Graph as numpy array of shape (n_edges, 2) or (n_edges, 3).
  Columns are [source, target] or [source, target, weight].

### Examples

```pycon
>>> vectors = np.random.rand(100, 10)
>>> graph = knn_graph(vectors, n_neighbors=5)
>>> graph.shape[1] == 3  # source, target, weight
True
```

### linked.datasrc.vectors.mutual_knn_graph(vectors, `*`, n_neighbors=15, metric='euclidean', mode='distance', approximate=True, ensure_connectivity='mst', n_jobs=-1)

Construct a mutual k-nearest neighbors graph.

An edge exists between points i and j only if i is among j’s k nearest neighbors
AND j is among i’s k nearest neighbors. This symmetrization reduces hub effects
and improves local structure preservation in high dimensions.

* **Parameters:**
  * **vectors** (`ndarray`) – Input data of shape (n_samples, n_features)
  * **n_neighbors** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of neighbors for each sample
  * **metric** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Distance metric
  * **mode** ([`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'connectivity'`, `'distance'`]) – ‘connectivity’ returns binary edges, ‘distance’ returns weighted edges
  * **approximate** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Use approximate nearest neighbors for speed
  * **ensure_connectivity** ([`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'none'`, `'mst'`, `'nn'`]) – 

    Method to ensure graph connectivity
    - ’none’: May result in disconnected components
    - ’mst’: Add minimum spanning tree edges
    - ’nn’: Connect isolated vertices to their nearest neighbor
  * **n_jobs** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of parallel jobs
* **Return type:**
  `ndarray`
* **Returns:**
  Graph as numpy array of shape (n_edges, 2) or (n_edges, 3)

### Examples

```pycon
>>> vectors = np.random.rand(50, 5)
>>> graph = mutual_knn_graph(vectors, n_neighbors=5)
>>> len(graph) > 0
True
```

### linked.datasrc.vectors.random_graph(n_nodes, `*`, model='erdos_renyi', p=None, m=None, k=None, weighted=False, seed=None)

Generate a random graph according to classical random graph models.

* **Parameters:**
  * **n_nodes** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of nodes in the graph
  * **model** ([`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'erdos_renyi'`, `'barabasi_albert'`, `'watts_strogatz'`]) – 

    Random graph model to use
    - ’erdos_renyi’: Each edge exists with probability p
    - ’barabasi_albert’: Preferential attachment, add m edges per new node
    - ’watts_strogatz’: Small-world, start with k-regular lattice, rewire with prob p
  * **p** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]) – Edge probability (erdos_renyi, watts_strogatz)
  * **m** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Edges per node (barabasi_albert)
  * **k** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Initial degree (watts_strogatz)
  * **weighted** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, assign random weights to edges
  * **seed** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Random seed for reproducibility
* **Return type:**
  `ndarray`
* **Returns:**
  Graph as numpy array of shape (n_edges, 2) or (n_edges, 3)

### Examples

```pycon
>>> graph = random_graph(20, model="erdos_renyi", p=0.3, seed=42)
>>> len(graph) > 0
True
```


# _autosummary/linked.util.html.md

# linked.util

Utils

### Functions

| `ordered_unique`(iterable)   |    |
|------------------------------|----|


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-23 20:25 UTC** from commit a5c3e6c on branch main, for **linked 0.0.7** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.7) is behind the latest release on PyPI (0.0.8): `pip install linked` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | a5c3e6ccbe3bd4fde821e479f609cb429b09dec3 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/linked         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/linked                                                                 |
| Run          | 51429622562                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | a5c3e6ccbe3bd4fde821e479f609cb429b09dec3 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                             |
|---------------|-----------------------------|
| theme         | auto (Sphinx theme shibuya) |
| accent        | #23691d                     |
| api_generator | autosummary                 |
| ignore        | tests/, scrap/, examples/   |
| agent_outputs | true                        |
| aggregates    | md                          |
| ai_artifacts  | true                        |

## Package on PyPI

Latest release: 0.0.8, newer than the documented version (0.0.7).

## Reproduce

```bash
git clone https://github.com/i2mint/linked && cd linked
git checkout a5c3e6ccbe3bd4fde821e479f609cb429b09dec3
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


