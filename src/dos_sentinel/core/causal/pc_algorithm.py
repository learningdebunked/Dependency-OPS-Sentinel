"""PC causal discovery and causal-graph root cause analysis."""

from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler


class PCAlgorithm:
    """
    PC algorithm for causal discovery (Spirtes, Glymour & Scheines, *Causation,
    Prediction, and Search*), plus root cause analysis helpers.

    The implementation follows the order-independent "PC-stable" variant:

    1. **Skeleton:** start from a complete graph and remove the edge ``i - j`` when
       ``X_i`` and ``X_j`` are independent given some subset ``S`` of ``i``'s other
       neighbours (Fisher-z test on partial correlation). ``S`` is stored as the
       separating set. Neighbour sets are frozen at the start of each depth, so the
       result doesn't depend on variable order.
    2. **V-structures:** for every unshielded triple ``i - k - j`` (``i``, ``j`` not
       adjacent), orient ``i -> k <- j`` when ``k`` is not in ``sepset(i, j)``.
    3. **Meek rules R1-R3:** propagate orientations without creating new
       v-structures or cycles.

    The result is a CPDAG stored in a ``networkx.DiGraph``: an oriented edge appears
    once (``i -> j``); an edge whose direction the data can't determine appears in
    both directions.

    Features:
    1. Causal graph construction using the PC algorithm
    2. Multi-signal correlation analysis
    3. Root cause identification
    4. Impact set calculation
    """

    def __init__(self, alpha: float = 0.05, max_cond_size: int = 3):
        """
        Initialize the PC algorithm.

        Args:
            alpha: Significance level for conditional independence tests.
            max_cond_size: Largest conditioning set to test. Unbounded PC is exponential
                in the number of variables, so the depth is capped (also by the sample
                count, since the Fisher-z test needs ``n > |S| + 3``).
        """
        self.alpha = alpha
        self.max_cond_size = max_cond_size
        self.graph: Optional[nx.DiGraph] = None
        self.sepsets: Dict[frozenset, Tuple[int, ...]] = {}
        self.correlation_matrix: Optional[pd.DataFrame] = None
        self.scaler = StandardScaler()
        self.var_names: Optional[List[str]] = None

    def fit(self, data: np.ndarray, var_names: Optional[List[str]] = None) -> "PCAlgorithm":
        """
        Run the PC algorithm on the input data.

        Args:
            data: 2D array of shape (n_samples, n_features)
            var_names: Optional list of variable names

        Returns:
            self: Returns the instance itself
        """
        data = np.asarray(data, dtype=float)
        if data.ndim != 2:
            raise ValueError("data must be a 2D array of shape (n_samples, n_variables)")
        n_vars = data.shape[1]
        self.var_names = list(var_names) if var_names else [f"X{i}" for i in range(n_vars)]
        if len(self.var_names) != n_vars:
            raise ValueError("var_names must have one name per column")

        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(data.T) if n_vars > 1 else np.ones((1, 1))
        self.correlation_matrix = pd.DataFrame(
            np.nan_to_num(np.atleast_2d(corr)), index=self.var_names, columns=self.var_names
        )

        skeleton = self._skeleton_discovery(data)
        self.graph = self._orient_graph(skeleton)
        return self

    def estimate_dag(self, data: np.ndarray, var_names: Optional[List[str]] = None) -> nx.DiGraph:
        """Fit and return the CPDAG with named nodes (used by ``AdvancedRCA``)."""
        return self.fit(data, var_names).get_named_graph()

    def get_causal_graph(self) -> nx.DiGraph:
        """The fitted CPDAG with integer nodes (column indices)."""
        if self.graph is None:
            raise ValueError("Must call fit() first")
        return self.graph

    # -- Step 1: skeleton ------------------------------------------------------------

    def _skeleton_discovery(self, data: np.ndarray) -> nx.Graph:
        n_samples, n_vars = data.shape
        graph = nx.complete_graph(n_vars, nx.Graph())
        self.sepsets = {}
        max_depth = max(0, min(self.max_cond_size, n_samples - 4))

        for depth in range(max_depth + 1):
            # PC-stable: neighbour sets are fixed for the whole depth
            adjacency = {node: set(graph.neighbors(node)) for node in graph.nodes()}
            if all(len(neigh) - 1 < depth for neigh in adjacency.values()):
                break
            for i, j in list(graph.edges()):
                for x, y in ((i, j), (j, i)):
                    if not graph.has_edge(x, y):
                        break
                    candidates = sorted(adjacency[x] - {y})
                    if len(candidates) < depth:
                        continue
                    for cond in combinations(candidates, depth):
                        if self._is_conditionally_independent(data, x, y, list(cond)):
                            graph.remove_edge(x, y)
                            self.sepsets[frozenset((x, y))] = cond
                            break
        return graph

    def _is_conditionally_independent(
        self, data: np.ndarray, i: int, j: int, cond_set: List[int]
    ) -> bool:
        """Fisher-z test of X_i independent of X_j given cond_set."""
        n = data.shape[0]
        if n - len(cond_set) - 3 <= 0:
            return False
        sub = data[:, [i, j, *cond_set]]
        if np.any(sub.std(axis=0) == 0):
            # A constant variable carries no information about anything else
            return True
        corr = np.corrcoef(sub, rowvar=False)
        if cond_set:
            try:
                precision = np.linalg.pinv(corr)
            except np.linalg.LinAlgError:
                return False
            denom = np.sqrt(precision[0, 0] * precision[1, 1])
            rho = -precision[0, 1] / denom if denom > 0 else 0.0
        else:
            rho = corr[0, 1]
        rho = float(np.clip(rho, -0.999999, 0.999999))
        z = 0.5 * np.log((1 + rho) / (1 - rho)) * np.sqrt(n - len(cond_set) - 3)
        p_value = 2 * (1 - stats.norm.cdf(abs(z)))
        return bool(p_value > self.alpha)

    # -- Steps 2 and 3: orientation ----------------------------------------------------

    def _orient_graph(self, skeleton: nx.Graph) -> nx.DiGraph:
        dag = nx.DiGraph()
        dag.add_nodes_from(skeleton.nodes())
        for u, v in skeleton.edges():  # every edge starts undirected (both directions)
            dag.add_edge(u, v)
            dag.add_edge(v, u)

        def adjacent(a: int, b: int) -> bool:
            return bool(dag.has_edge(a, b) or dag.has_edge(b, a))

        def undirected(a: int, b: int) -> bool:
            return bool(dag.has_edge(a, b) and dag.has_edge(b, a))

        def orient(a: int, b: int) -> None:
            if dag.has_edge(b, a):
                dag.remove_edge(b, a)

        # V-structures: i -> k <- j when k is not in sepset(i, j)
        for k in skeleton.nodes():
            for i, j in combinations(sorted(skeleton.neighbors(k)), 2):
                if skeleton.has_edge(i, j):
                    continue
                if k not in self.sepsets.get(frozenset((i, j)), ()):
                    if dag.has_edge(i, k) and dag.has_edge(j, k):
                        orient(i, k)
                        orient(j, k)

        # Meek rules, applied until nothing changes
        changed = True
        while changed:
            changed = False
            for a, b in list(dag.edges()):
                if not undirected(a, b):
                    continue
                # R1: c -> a - b, c not adjacent to b  =>  a -> b
                if any(
                    not dag.has_edge(a, c) and not adjacent(c, b)
                    for c in dag.predecessors(a)
                    if c != b
                ):
                    orient(a, b)
                    changed = True
                    continue
                # R2: a -> c -> b  =>  a -> b (avoid a cycle)
                if any(
                    not dag.has_edge(c, a) and dag.has_edge(c, b) and not dag.has_edge(b, c)
                    for c in dag.successors(a)
                    if c != b
                ):
                    orient(a, b)
                    changed = True
                    continue
                # R3: a - c -> b, a - d -> b, c and d not adjacent  =>  a -> b
                parents_of_b = [
                    c
                    for c in dag.predecessors(b)
                    if c != a and not dag.has_edge(b, c) and undirected(a, c)
                ]
                if any(not adjacent(c, d) for c, d in combinations(parents_of_b, 2)):
                    orient(a, b)
                    changed = True
        return dag

    def analyze_root_causes(
        self, metrics: Dict[str, np.ndarray], timestamps: np.ndarray
    ) -> Dict[str, Any]:
        """
        Perform root cause analysis on the given metrics.

        Args:
            metrics: Dictionary of metric name to time series values
            timestamps: Array of timestamps for the time series

        Returns:
            Dictionary containing analysis results
        """
        # Prepare data
        df = self._prepare_data(metrics, timestamps)

        # Fit PC algorithm if not already done
        if self.graph is None:
            self.fit(df.values, list(metrics.keys()))

        # Detect anomalies
        anomalies = self._detect_anomalies(df)

        # Find root causes
        root_causes = self._identify_root_causes(anomalies)

        # Calculate impact sets
        impact_sets = self._calculate_impact_sets(root_causes)

        return {
            "root_causes": root_causes,
            "impact_sets": impact_sets,
            "graph": self.get_named_graph(),
            "correlation_matrix": self.correlation_matrix,
            "anomalies": anomalies,
        }

    def _prepare_data(self, metrics: Dict[str, np.ndarray], timestamps: np.ndarray) -> pd.DataFrame:
        """Convert metrics to a pandas DataFrame with proper indexing."""
        df = pd.DataFrame(metrics)
        df.index = pd.to_datetime(timestamps)
        return pd.DataFrame(self.scaler.fit_transform(df), columns=df.columns, index=df.index)

    def _detect_anomalies(self, df: pd.DataFrame) -> Dict[str, float]:
        """Detect anomalies in the time series data."""
        anomalies = {}
        for col in df.columns:
            z_scores = np.abs(stats.zscore(df[col]))
            max_z = np.max(z_scores)
            if max_z > 3:  # Threshold for anomaly
                anomalies[col] = float(max_z)
        return anomalies

    def _identify_root_causes(self, anomalies: Dict[str, float]) -> List[Dict]:
        """Identify root causes from anomalies using causal graph."""
        if not anomalies or not self.var_names:
            return []

        named_graph = self.get_named_graph()
        impact_scores = {}

        for node in named_graph.nodes():
            if node in anomalies:
                in_degree = named_graph.in_degree(node)
                out_degree = named_graph.out_degree(node)
                impact_scores[node] = {
                    "score": (in_degree - out_degree) * anomalies[node],
                    "anomaly_score": anomalies[node],
                    "in_degree": in_degree,
                    "out_degree": out_degree,
                }

        return [
            {"node": k, **v}
            for k, v in sorted(impact_scores.items(), key=lambda x: x[1]["score"], reverse=True)
        ]

    def _calculate_impact_sets(
        self, root_causes: List[Dict], max_distance: int = 3
    ) -> Dict[str, List[str]]:
        """Calculate impact sets for each root cause."""
        if not self.var_names:
            return {}

        named_graph = self.get_named_graph()
        impact_sets = {}

        for rc in root_causes:
            node = rc["node"]
            impact_set = set()
            queue = [(node, 0)]

            while queue:
                current, distance = queue.pop(0)
                if distance > 0:
                    impact_set.add(current)
                if distance < max_distance:
                    for neighbor in named_graph.successors(current):
                        queue.append((neighbor, distance + 1))

            impact_sets[node] = sorted(list(impact_set))

        return impact_sets

    def get_named_graph(self) -> nx.DiGraph:
        """Get the causal graph with named nodes."""
        if not self.var_names or self.graph is None:
            return nx.DiGraph()

        named_graph = nx.DiGraph()
        named_graph.add_nodes_from(self.var_names)

        for u, v in self.graph.edges():
            named_graph.add_edge(self.var_names[u], self.var_names[v])

        return named_graph

    def get_causal_paths(
        self, source: str, target: str, max_path_length: int = 3
    ) -> List[List[str]]:
        """
        Get all causal paths from source to target.

        Args:
            source: Source node name
            target: Target node name
            max_path_length: Maximum path length to consider

        Returns:
            List of paths, where each path is a list of node names
        """
        named_graph = self.get_named_graph()
        try:
            return list(
                nx.all_simple_paths(
                    named_graph, source=source, target=target, cutoff=max_path_length
                )
            )
        except (nx.NodeNotFound, nx.NetworkXNoPath):
            return []
