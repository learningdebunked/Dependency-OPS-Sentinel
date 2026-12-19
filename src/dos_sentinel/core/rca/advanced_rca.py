# src/dos_sentinel/core/rca/advanced_rca.py
import hashlib
import logging
import warnings
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache, partial
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import matplotlib.pyplot as plt
import networkx as nx
import networkx.algorithms.community as nx_comm
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from matplotlib.gridspec import GridSpec
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from tqdm import tqdm

from ..causal.pc_algorithm import PCAlgorithm


@dataclass
class RCAResult:
    """
    Enhanced container for Root Cause Analysis results with causal inference.
    """

    root_causes: List[Dict]
    impact_graph: nx.DiGraph
    confidence_scores: Dict[str, float]
    supporting_metrics: Dict[str, List[str]]
    causal_graph: Optional[nx.DiGraph] = None
    temporal_correlation: Optional[np.ndarray] = None
    spatial_correlation: Optional[np.ndarray] = None
    granger_causality: Optional[Dict[Tuple[str, str], Dict]] = None
    intervention_effects: Optional[Dict[Tuple[str, str], Dict]] = None
    communities: Optional[List[Set[str]]] = None
    metric_names: Optional[List[str]] = None
    _cache: Dict[str, Any] = field(default_factory=dict)

    def get_root_cause_summary(self, top_n: int = 5) -> List[Dict]:
        """Get a summary of top root causes with their evidence."""
        return sorted(
            [
                {
                    "node": rc["node"],
                    "score": rc["score"],
                    "confidence": self.confidence_scores.get(rc["node"], 0),
                    "impact": len(self.impact_graph.out_edges(rc["node"])),
                    "evidence": self.supporting_metrics.get(rc["node"], []),
                }
                for rc in self.root_causes
            ],
            key=lambda x: x["score"],
            reverse=True,
        )[:top_n]

    def get_causal_paths(
        self, source: str, target: str, max_path_length: int = 3
    ) -> List[List[str]]:
        """Get all causal paths from source to target up to max_path_length."""
        if (
            not self.causal_graph
            or source not in self.causal_graph
            or target not in self.causal_graph
        ):
            return []
        cache_key = f"paths_{source}_{target}_{max_path_length}"
        if cache_key not in self._cache:
            self._cache[cache_key] = list(
                nx.all_simple_paths(self.causal_graph, source, target, cutoff=max_path_length)
            )
        return self._cache[cache_key]

    def get_granger_causality(
        self, cause: str, effect: str, lag: Optional[int] = None
    ) -> Optional[Dict]:
        """Get Granger causality test results between two metrics."""
        if not self.granger_causality:
            return None

        if lag is None:
            lags = [
                k
                for k in self.granger_causality.get((cause, effect), {}).keys()
                if isinstance(k, int)
            ]
            if not lags:
                return None
            lag = max(lags)

        return self.granger_causality.get((cause, effect), {}).get(lag)

    def get_intervention_effect(self, cause: str, effect: str) -> Optional[Dict]:
        """Get estimated average treatment effect of cause on effect."""
        return (self.intervention_effects or {}).get((cause, effect))

    def get_community(self, node: str) -> Optional[Set[str]]:
        """Get the community containing the given node."""
        if not self.communities:
            return None
        return next((comm for comm in self.communities if node in comm), None)

    def get_impact_set(self, node: str, max_depth: int = 2) -> Set[str]:
        """Get all nodes impacted by the given node within max_depth hops."""
        if node not in self.impact_graph:
            return set()
        return set(
            nx.single_source_shortest_path_length(self.impact_graph, node, cutoff=max_depth).keys()
        ) - {node}


class AdvancedRCA:
    """
    Advanced Root Cause Analysis with Causal Inference.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        max_lag: int = 5,
        max_workers: int = 4,
        min_confidence: float = 0.7,
        cache_size: int = 1000,
        progress: bool = False,
    ):
        """
        Initialize the AdvancedRCA.

        Args:
            progress: Show a progress bar while computing Granger causality.
        """
        self.alpha = alpha
        self.progress = progress
        self.max_lag = max_lag
        self.max_workers = max_workers
        self.min_confidence = min_confidence
        self.cache_size = cache_size
        self.pc_algorithm = PCAlgorithm(alpha=alpha)
        self.causal_graph = None
        self.var_names = None
        self.logger = logging.getLogger(__name__)
        self._init_metrics()
        self._init_caches()

    def _init_metrics(self):
        """Initialize performance metrics."""
        self.metrics = {
            "total_analyses": 0,
            "avg_processing_time": 0,
            "detected_root_causes": 0,
            "false_positives": 0,
            "false_negatives": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        }

    def _init_caches(self):
        """Initialize LRU caches for performance optimization."""
        self._granger_cache = {}
        self._correlation_cache = {}
        self._community_cache = {}

    def clear_caches(self):
        """Clear all internal caches."""
        self._init_caches()
        self.logger.info("All caches cleared")

    def analyze(
        self,
        metrics: Dict[str, Union[pd.Series, np.ndarray]],
        anomalies: Dict[str, float],
        topology: Optional[nx.DiGraph] = None,
        adj_matrix: Optional[np.ndarray] = None,
        domain_knowledge: Optional[Dict[str, Any]] = None,
    ) -> RCAResult:
        """
        Perform comprehensive root cause analysis.

        ``metrics`` columns are the nodes. ``topology`` (known dependencies) is combined with
        the graph learned from the data; ``adj_matrix`` must use the order of ``metrics`` and
        is returned as ``spatial_correlation`` but not used in scoring.
        """
        start_time = datetime.now()

        try:
            # Correlations of constant series and similar numerical edge cases warn; keep
            # that quiet here rather than with a filter for the whole process.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return self._analyze(
                    metrics, anomalies, topology, adj_matrix, domain_knowledge, start_time
                )
        except Exception as e:
            self.logger.error(f"Error during RCA analysis: {str(e)}", exc_info=True)
            raise

    def _analyze(self, metrics, anomalies, topology, adj_matrix, domain_knowledge, start_time):
        # Prepare and preprocess data
        df = self._prepare_data(metrics)
        if df.empty:
            raise ValueError("No valid metrics data provided")

        # Compute correlations in parallel
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_temporal = executor.submit(self._compute_temporal_correlation, df)
            future_spatial = (
                executor.submit(self._compute_spatial_correlation, adj_matrix)
                if adj_matrix is not None
                else None
            )
            future_causal = executor.submit(self._learn_causal_graph, df)

            # Get results
            temporal_corr = future_temporal.result()
            spatial_corr = future_spatial.result() if future_spatial else None
            causal_graph = future_causal.result()

        # Combine known dependencies with the learned graph (topology wins on attributes)
        if topology is not None:
            causal_graph = nx.compose(causal_graph, self._augment_topology(topology, df))

        if domain_knowledge:
            causal_graph = self._apply_domain_knowledge(causal_graph, domain_knowledge)

        # Identify candidate root causes
        candidates = self._identify_candidates(anomalies)
        if not candidates:
            self.logger.warning("No valid root cause candidates found")
            return self._create_empty_result()

        self.causal_graph = causal_graph

        # Scoring uses the Granger results, so they're computed first
        granger_causality = self._compute_granger_causality(df)
        root_causes = self._score_root_causes(
            candidates,
            anomalies,
            causal_graph,
            temporal_corr,
            columns=df.columns.tolist(),
            granger_causality=granger_causality,
        )

        # Build impact graph and detect communities
        impact_graph = self._build_impact_graph(root_causes, causal_graph)
        communities = self._find_communities(impact_graph)

        # Calculate confidence scores and supporting metrics
        confidence_scores = self._calculate_confidence_scores(impact_graph, root_causes)
        supporting_metrics = self._find_supporting_metrics(impact_graph, root_causes, communities)

        # Estimate intervention effects
        intervention_effects = self._estimate_intervention_effects(df, causal_graph)

        # Update metrics
        self._update_metrics(len(root_causes), start_time)

        return RCAResult(
            root_causes=root_causes,
            impact_graph=impact_graph,
            confidence_scores=confidence_scores,
            supporting_metrics=supporting_metrics,
            causal_graph=causal_graph,
            temporal_correlation=temporal_corr,
            spatial_correlation=spatial_corr,
            granger_causality=granger_causality,
            intervention_effects=intervention_effects,
            communities=communities,
            metric_names=list(metrics.keys()),
        )

    def _compute_granger_causality(
        self, df: pd.DataFrame, max_lag: Optional[int] = None
    ) -> Dict[Tuple[str, str], Dict]:
        """Compute Granger causality between all pairs of time series."""
        max_lag = max_lag or self.max_lag
        metrics = df.columns.tolist()
        results = {}

        # Check cache first; the key covers the data, not just its length
        digest = hashlib.sha1(pd.util.hash_pandas_object(df, index=True).values.tobytes())
        cache_key = (tuple(metrics), digest.hexdigest(), max_lag)
        if cache_key in self._granger_cache:
            self.metrics["cache_hits"] += 1
            return self._granger_cache[cache_key]

        self.metrics["cache_misses"] += 1

        def _granger_test(cause, effect):
            try:
                # Check for stationarity
                p_value_adf = adfuller(df[cause])[1]
                if p_value_adf > 0.05:  # Not stationary
                    df_diff = df[[cause, effect]].diff().dropna()
                    test_data = df_diff[[effect, cause]]
                else:
                    test_data = df[[effect, cause]]

                # Run Granger test
                test_result = grangercausalitytests(test_data, maxlag=max_lag, verbose=False)

                # Find best lag based on AIC
                best_lag = min(
                    test_result.keys(),
                    key=lambda x: test_result[x][1][0].aic if x > 0 else float("inf"),
                )

                # Get test results
                test_stats = test_result[best_lag][0]
                p_value = test_stats.get("ssr_ftest", [None, None, None, None])[1]

                return (cause, effect), {
                    "lag": best_lag,
                    "p_value": p_value,
                    "significant": p_value is not None and p_value < self.alpha,
                    "test_statistic": test_stats,
                }
            except Exception as e:
                self.logger.debug(f"Granger test failed for {cause}->{effect}: {str(e)}")
                return (cause, effect), None

        # Run tests in parallel with progress bar
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(metrics))) as executor:
            futures = []
            for cause in metrics:
                for effect in metrics:
                    if cause != effect:
                        futures.append(executor.submit(_granger_test, cause, effect))

            # Process results as they complete
            completed = as_completed(futures)
            if self.progress:
                completed = tqdm(completed, total=len(futures), desc="Computing Granger causality")
            for future in completed:
                (cause, effect), result = future.result()
                if result:
                    results[(cause, effect)] = result

        # Cache results
        if len(self._granger_cache) >= self.cache_size:
            self._granger_cache.pop(next(iter(self._granger_cache)))
        self._granger_cache[cache_key] = results

        return results

    def _estimate_intervention_effects(
        self, df: pd.DataFrame, causal_graph: nx.DiGraph
    ) -> Dict[Tuple[str, str], Dict]:
        """Estimate average treatment effects using causal graph and propensity score matching."""
        effects = {}

        for u, v in causal_graph.edges():
            try:
                if (u, v) in effects:
                    continue

                treatment = df[u].values
                outcome = df[v].values
                parents = list(causal_graph.predecessors(v))

                if len(parents) > 1:
                    covariates = df[parents].values

                    # Standardize covariates
                    cov_mean = np.nanmean(covariates, axis=0)
                    cov_std = np.nanstd(covariates, axis=0) + 1e-8
                    covariates = (covariates - cov_mean) / cov_std

                    # Handle missing values
                    mask = ~np.isnan(covariates).any(axis=1)
                    if np.any(mask):
                        treatment = treatment[mask]
                        outcome = outcome[mask]
                        covariates = covariates[mask]

                    if len(treatment) > 10:
                        # Estimate propensity scores
                        ps_model = LogisticRegression(
                            penalty="l2", C=1.0, max_iter=1000, random_state=42
                        )

                        treatment_bin = (treatment > np.median(treatment)).astype(int)
                        ps_model.fit(covariates, treatment_bin)
                        ps = ps_model.predict_proba(covariates)[:, 1]

                        # Calculate weights
                        weights = np.where(
                            treatment_bin == 1,
                            1 / np.maximum(ps, 0.05),
                            1 / np.maximum(1 - ps, 0.05),
                        )

                        # Weighted regression
                        X = sm.add_constant(treatment.reshape(-1, 1))
                        wls_model = sm.WLS(outcome, X, weights=weights)
                        wls_results = wls_model.fit()

                        if len(wls_results.params) > 1:
                            effects[(u, v)] = {
                                "effect": wls_results.params[1],
                                "p_value": wls_results.pvalues[1],
                                "ci_lower": wls_results.conf_int().iloc[1, 0],
                                "ci_upper": wls_results.conf_int().iloc[1, 1],
                            }

                # Fallback to simple regression
                if (u, v) not in effects:
                    X = sm.add_constant(treatment)
                    model = sm.OLS(outcome, X, missing="drop").fit()
                    if len(model.params) > 1:
                        effects[(u, v)] = {
                            "effect": model.params[1],
                            "p_value": model.pvalues[1],
                            "ci_lower": model.conf_int().iloc[1, 0],
                            "ci_upper": model.conf_int().iloc[1, 1],
                        }

            except Exception as e:
                self.logger.debug(f"Failed to estimate effect {u}->{v}: {str(e)}")
                continue

        return effects

    def plot_correlations(
        self,
        result: RCAResult,
        output_file: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 10),
        cmap: str = "YlOrRd",
        dpi: int = 300,
    ) -> None:
        """
        Enhanced visualization of correlation matrices.
        """
        if result.temporal_correlation is None and result.spatial_correlation is None:
            self.logger.warning("No correlation data available to plot")
            return

        plot_count = sum(
            [result.temporal_correlation is not None, result.spatial_correlation is not None]
        )

        if plot_count == 0:
            return

        # Create figure with appropriate layout
        fig = plt.figure(figsize=figsize, constrained_layout=True)
        gs = GridSpec(1, plot_count, figure=fig)

        current_ax = 0

        # Plot temporal correlation
        if result.temporal_correlation is not None:
            ax = fig.add_subplot(gs[0, current_ax])
            mask = np.triu(np.ones_like(result.temporal_correlation, dtype=bool))

            sns.heatmap(
                result.temporal_correlation,
                mask=mask,
                annot=False,
                fmt=".2f",
                cmap=cmap,
                vmin=0,
                vmax=1,
                xticklabels=(
                    result.metric_names
                    if result.metric_names and len(result.metric_names) < 20
                    else False
                ),
                yticklabels=(
                    result.metric_names
                    if result.metric_names and len(result.metric_names) < 20
                    else False
                ),
                ax=ax,
                cbar_kws={"label": "Correlation Coefficient"},
            )

            ax.set_title("Temporal Correlation", pad=20)
            ax.set_xticks(
                ax.get_xticks(),
                ax.get_xticklabels(),
                rotation=45,
                ha="right",
                rotation_mode="anchor",
            )
            ax.set_yticks(ax.get_yticks(), ax.get_yticklabels(), rotation=0)

            # Add grid lines
            if result.metric_names:
                ax.set_xticks(np.arange(0.5, len(result.metric_names)), minor=True)
                ax.set_yticks(np.arange(0.5, len(result.metric_names)), minor=True)
                ax.grid(which="minor", color="w", linestyle="-", linewidth=0.5)

            current_ax += 1

        # Plot spatial correlation
        if result.spatial_correlation is not None:
            ax = fig.add_subplot(gs[0, current_ax])
            mask = np.triu(np.ones_like(result.spatial_correlation, dtype=bool))

            sns.heatmap(
                result.spatial_correlation,
                mask=mask,
                annot=False,
                fmt=".2f",
                cmap=cmap,
                vmin=0,
                vmax=1,
                xticklabels=(
                    result.metric_names
                    if result.metric_names and len(result.metric_names) < 20
                    else False
                ),
                yticklabels=(
                    result.metric_names
                    if result.metric_names and len(result.metric_names) < 20
                    else False
                ),
                ax=ax,
                cbar_kws={"label": "Spatial Correlation"},
            )

            ax.set_title("Spatial Correlation", pad=20)
            ax.set_xticks(
                ax.get_xticks(),
                ax.get_xticklabels(),
                rotation=45,
                ha="right",
                rotation_mode="anchor",
            )
            ax.set_yticks(ax.get_yticks(), ax.get_yticklabels(), rotation=0)

            # Add grid lines
            if result.metric_names:
                ax.set_xticks(np.arange(0.5, len(result.metric_names)), minor=True)
                ax.set_yticks(np.arange(0.5, len(result.metric_names)), minor=True)
                ax.grid(which="minor", color="w", linestyle="-", linewidth=0.5)

        # Add title and adjust layout
        plt.suptitle("Correlation Analysis", y=1.02, fontsize=14, fontweight="bold")

        # Save or show the plot
        if output_file:
            plt.savefig(output_file, bbox_inches="tight", dpi=dpi)
            self.logger.info(f"Saved correlation plot to {output_file}")
            plt.close()
        else:
            plt.show()

    def _score_root_causes(
        self,
        candidates,
        anomalies,
        causal_graph,
        temporal_corr,
        columns: Optional[List[str]] = None,
        granger_causality: Optional[Dict[Tuple[str, str], Dict]] = None,
    ):
        """
        Score root causes based on various factors.

        ``temporal_corr`` is indexed in the order of ``columns`` (the metrics DataFrame's
        columns), which can differ from the causal graph's node order. ``granger_score`` is
        the share of the other anomalous nodes the candidate significantly Granger-causes.
        """
        scores = []
        if columns is None:
            columns = list(causal_graph.nodes())
        node_indices = {node: i for i, node in enumerate(columns)}
        granger_causality = granger_causality or {}

        for candidate in candidates:
            try:
                anomaly_score = anomalies.get(candidate, 0)
                impact = (
                    causal_graph.out_degree(candidate, weight="weight")
                    if candidate in causal_graph
                    else 0.0
                )

                # Calculate temporal correlation with other anomalies
                temp_corr_sum = 0
                temp_corr_count = 0

                for other in anomalies:
                    if other != candidate and other in node_indices and candidate in node_indices:
                        i = node_indices[candidate]
                        j = node_indices[other]
                        if (
                            i < temporal_corr.shape[0]
                            and j < temporal_corr.shape[1]
                            and not np.isnan(temporal_corr[i, j])
                        ):
                            temp_corr_sum += abs(temporal_corr[i, j])
                            temp_corr_count += 1

                temporal_score = temp_corr_sum / max(1, temp_corr_count)
                community_score = self._compute_community_score(candidate, causal_graph)

                others = [o for o in candidates if o != candidate]
                granger_score = (
                    sum(
                        1
                        for o in others
                        if (granger_causality.get((candidate, o)) or {}).get("significant")
                    )
                    / len(others)
                    if others
                    else 0.0
                )

                # Combine scores
                score = (
                    0.35 * anomaly_score
                    + 0.25 * impact
                    + 0.15 * temporal_score
                    + 0.15 * granger_score
                    + 0.1 * community_score
                )

                scores.append(
                    {
                        "node": candidate,
                        "score": score,
                        "anomaly_score": anomaly_score,
                        "impact": impact,
                        "temporal_correlation": temporal_score,
                        "granger_score": granger_score,
                        "community_score": community_score,
                    }
                )

            except Exception as e:
                self.logger.error(f"Error scoring candidate {candidate}: {str(e)}")
                continue

        return sorted(scores, key=lambda x: x["score"], reverse=True)

    def _compute_community_score(self, node: str, graph: nx.Graph) -> float:
        """Compute community-based score for a node."""
        if node not in graph:
            return 0.0

        try:
            undirected = graph.to_undirected()
            # Cache communities per graph (not per node name, which outlives the graph)
            key = (
                tuple(sorted(map(str, graph.nodes()))),
                tuple(sorted((str(u), str(v)) for u, v in graph.edges())),
            )
            communities = self._community_cache.get(key)
            if communities is None:
                communities = list(nx_comm.louvain_communities(undirected, seed=0))
                if len(self._community_cache) >= self.cache_size:
                    self._community_cache.pop(next(iter(self._community_cache)))
                self._community_cache[key] = communities
            node_community = next((c for c in communities if node in c), None)

            if not node_community:
                return 0.0

            community_size = len(node_community)
            community_degree = sum(undirected.degree(n) for n in node_community)
            node_degree = undirected.degree(node)

            score = (
                (node_degree / community_degree) * (1 - 1 / community_size)
                if community_degree > 0
                else 0.0
            )

            return score

        except Exception as e:
            self.logger.debug(f"Community detection failed: {str(e)}")
            return 0.0

    def _build_impact_graph(
        self, root_causes: List[Dict], causal_graph: Optional[nx.DiGraph] = None
    ) -> nx.DiGraph:
        """
        Build a directed graph from each root cause to the nodes it affects.

        Edges are the root causes' out-edges in the causal graph (the one passed, or the
        last one ``analyze`` learned). Other nodes are added as they're reached.
        """
        causal_graph = causal_graph if causal_graph is not None else self.causal_graph
        G = nx.DiGraph()

        for rc in root_causes:
            G.add_node(rc["node"], score=rc["score"])

        if causal_graph is None:
            return G

        for rc in root_causes:
            node = rc["node"]
            if node not in causal_graph:
                continue
            for successor in causal_graph.successors(node):
                weight = causal_graph[node][successor].get("weight", 1.0)
                G.add_edge(node, successor, weight=abs(weight) if weight else 1.0)

        return G

    def _find_communities(self, graph: nx.Graph) -> List[Set[str]]:
        """Detect communities in the impact graph."""
        try:
            undirected = graph.to_undirected()
            return list(nx_comm.louvain_communities(undirected, seed=0))
        except Exception as e:
            self.logger.warning(f"Community detection failed: {str(e)}")
            return [set(graph.nodes())] if graph.nodes() else []

    def _calculate_confidence_scores(
        self, impact_graph: nx.DiGraph, root_causes: Optional[List[Dict]] = None
    ) -> Dict[str, float]:
        """Calculate confidence scores for root causes (every node if none are given)."""
        if not impact_graph.nodes():
            return {}

        nodes = [rc["node"] for rc in root_causes] if root_causes is not None else impact_graph

        # Simple confidence based on out-degree and node degree
        confidence = {}
        for node in nodes:
            out_degree = impact_graph.out_degree(node, weight="weight")
            in_degree = impact_graph.in_degree(node, weight="weight")
            total_degree = out_degree + in_degree

            # Higher confidence for nodes that affect many but are affected by few
            if total_degree > 0:
                confidence[node] = out_degree / total_degree
            else:
                confidence[node] = 0.0

        return confidence

    def _find_supporting_metrics(
        self,
        impact_graph: nx.DiGraph,
        root_causes: Optional[List[Dict]] = None,
        communities: Optional[List[Set[str]]] = None,
    ) -> Dict[str, List[str]]:
        """Find supporting metrics for each root cause (every node if none are given)."""
        supporting_metrics = {}
        nodes = [rc["node"] for rc in root_causes] if root_causes is not None else impact_graph

        for node in nodes:
            supporters = []

            # Get direct children as supporting evidence
            for child in impact_graph.successors(node):
                supporters.append(f"affects_{child}")

            # Get nodes from the same community
            if communities:
                node_community = next((c for c in communities if node in c), None)
                if node_community:
                    for member in node_community:
                        if member != node and not impact_graph.has_edge(node, member):
                            supporters.append(f"co_occurs_with_{member}")

            supporting_metrics[node] = supporters[:5]  # Limit to top 5

        return supporting_metrics

    def _apply_domain_knowledge(
        self, causal_graph: nx.DiGraph, domain_knowledge: Dict[str, Any]
    ) -> nx.DiGraph:
        """Apply domain knowledge constraints to the causal graph."""
        required_edges = domain_knowledge.get("required_edges", [])
        forbidden_edges = domain_knowledge.get("forbidden_edges", [])

        # Add required edges
        for u, v in required_edges:
            if u in causal_graph and v in causal_graph:
                causal_graph.add_edge(u, v, weight=1.0, source="domain_knowledge")

        # Remove forbidden edges
        for u, v in forbidden_edges:
            if causal_graph.has_edge(u, v):
                causal_graph.remove_edge(u, v)

        return causal_graph

    def _update_metrics(self, num_root_causes: int, start_time: datetime):
        """Update performance metrics."""
        self.metrics["total_analyses"] += 1
        self.metrics["detected_root_causes"] += num_root_causes
        duration = (datetime.now() - start_time).total_seconds()
        self.metrics["avg_processing_time"] = (
            self.metrics["avg_processing_time"] * (self.metrics["total_analyses"] - 1) + duration
        ) / self.metrics["total_analyses"]

    def _create_empty_result(self) -> RCAResult:
        """Create an empty result object."""
        return RCAResult(
            root_causes=[], impact_graph=nx.DiGraph(), confidence_scores={}, supporting_metrics={}
        )

    def _prepare_data(self, metrics: Dict[str, Union[pd.Series, np.ndarray]]) -> pd.DataFrame:
        """Prepare and preprocess input data."""
        try:
            df = pd.DataFrame(metrics)
            return df.dropna(how="all")
        except Exception as e:
            self.logger.error(f"Error preparing data: {str(e)}")
            return pd.DataFrame()

    def _compute_temporal_correlation(self, df: pd.DataFrame) -> np.ndarray:
        """Compute temporal correlation matrix."""
        try:
            return df.corr().fillna(0).values
        except Exception as e:
            self.logger.error(f"Error computing temporal correlation: {str(e)}")
            return np.eye(len(df.columns))

    def _compute_spatial_correlation(self, adj_matrix: np.ndarray) -> np.ndarray:
        """Compute spatial correlation matrix."""
        try:
            if adj_matrix is None:
                return None
            # Convert to similarity matrix
            return 1 / (1 + adj_matrix)
        except Exception as e:
            self.logger.error(f"Error computing spatial correlation: {str(e)}")
            return None

    def _learn_causal_graph(self, df: pd.DataFrame) -> nx.DiGraph:
        """Learn causal graph structure from data."""
        try:
            # Use PC algorithm for causal discovery
            self.var_names = df.columns.tolist()
            return self.pc_algorithm.estimate_dag(df.values, self.var_names)
        except Exception as e:
            self.logger.error(f"Error learning causal graph: {str(e)}")
            return nx.DiGraph()

    def _identify_candidates(self, anomalies: Dict[str, float]) -> List[str]:
        """Identify candidate root causes from anomalies."""
        return [k for k, v in anomalies.items() if v > self.min_confidence]

    def _augment_topology(self, topology: nx.DiGraph, df: pd.DataFrame) -> nx.DiGraph:
        """
        Augment the topology with data-driven relationships.

        Args:
            topology: Initial topology graph
            df: Time series data

        Returns:
            Augmented topology graph
        """
        # Make a copy to avoid modifying the input
        augmented = topology.copy()

        # Add data-driven edges based on correlation and domain knowledge
        correlation_matrix = df.corr().abs()

        for i, node1 in enumerate(df.columns):
            for j, node2 in enumerate(df.columns[i + 1 :], i + 1):
                if node1 != node2 and correlation_matrix.iloc[i, j] > 0.7:
                    # Add edge in both directions with correlation as weight
                    if not augmented.has_edge(node1, node2):
                        augmented.add_edge(
                            node1, node2, weight=correlation_matrix.iloc[i, j], type="data_driven"
                        )
                    if not augmented.has_edge(node2, node1):
                        augmented.add_edge(
                            node2, node1, weight=correlation_matrix.iloc[i, j], type="data_driven"
                        )

        return augmented


class AdvancedRCACausal(AdvancedRCA):
    """
    Enhanced RCA with advanced causal inference capabilities.
    """

    def estimate_intervention_effects(
        self,
        df: pd.DataFrame,
        causal_graph: nx.DiGraph,
        method: str = "propensity_score",
        n_bootstrap: int = 100,
    ) -> Dict[Tuple[str, str], Dict]:
        """
        Estimate intervention effects using specified method.

        Args:
            df: DataFrame with time series data
            causal_graph: Causal graph
            method: Estimation method ('propensity_score', 'matching', 'regression')
            n_bootstrap: Number of bootstrap samples for confidence intervals

        Returns:
            Dictionary mapping (cause, effect) to effect estimates
        """
        effects = {}

        for u, v in causal_graph.edges():
            try:
                if method == "propensity_score":
                    effect = self._estimate_with_propensity_score(df, u, v)
                elif method == "matching":
                    effect = self._estimate_with_matching(df, u, v)
                else:
                    effect = self._estimate_with_regression(df, u, v)

                # Add bootstrap confidence intervals if requested
                if n_bootstrap > 1:
                    bootstrap_effects = [
                        self._bootstrap_effect(df, u, v, method) for _ in range(n_bootstrap)
                    ]
                    effect["ci_lower"] = np.percentile(bootstrap_effects, 2.5)
                    effect["ci_upper"] = np.percentile(bootstrap_effects, 97.5)

                effects[(u, v)] = effect

            except Exception as e:
                self.logger.warning(f"Failed to estimate effect {u}->{v}: {str(e)}")
                continue

        return effects

    def _estimate_with_propensity_score(
        self, df: pd.DataFrame, treatment: str, outcome: str
    ) -> Dict[str, float]:
        """
        Estimate treatment effect using propensity score weighting.
        """
        # Prepare data
        X = df[[c for c in df.columns if c != outcome]]  # Covariates
        y = df[outcome]
        t = (df[treatment] > df[treatment].median()).astype(int)  # Binarize treatment

        # Estimate propensity scores
        ps_model = LogisticRegression(penalty="l2", C=1.0, max_iter=1000)
        ps_model.fit(X, t)
        ps = ps_model.predict_proba(X)[:, 1]

        # Calculate weights
        weights = np.where(
            t == 1,
            1 / np.maximum(ps, 0.05),  # Clip to avoid extreme weights
            1 / np.maximum(1 - ps, 0.05),
        )

        # Weighted regression
        X_adj = sm.add_constant(df[[treatment]])
        wls_model = sm.WLS(y, X_adj, weights=weights)
        wls_results = wls_model.fit()

        return {
            "effect": wls_results.params[1],
            "p_value": wls_results.pvalues[1],
            "method": "propensity_score",
        }

    def _estimate_with_matching(
        self, df: pd.DataFrame, treatment: str, outcome: str, n_neighbors: int = 5
    ) -> Dict[str, float]:
        """
        Estimate treatment effect using nearest neighbor matching.
        """
        from sklearn.neighbors import NearestNeighbors

        # Prepare data
        X = df[[c for c in df.columns if c != outcome]]  # Covariates
        y = df[outcome].values
        t = (df[treatment] > df[treatment].median()).astype(int).values  # Treatment
        X_std = StandardScaler().fit_transform(X)

        # Fit nearest neighbors
        nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(X_std)

        # Find matches for each treated unit
        treated_idx = np.where(t == 1)[0]
        control_idx = np.where(t == 0)[0]

        # Calculate treatment effect for each treated unit
        treatment_effects = []
        for i in treated_idx:
            # Find nearest neighbors in control group
            _, neighbor_indices = nbrs.kneighbors(X_std[i].reshape(1, -1))
            matched_controls = [idx for idx in neighbor_indices[0] if idx in control_idx]

            if matched_controls:
                # Calculate treatment effect
                treatment_effect = y[i] - np.mean(y[matched_controls])
                treatment_effects.append(treatment_effect)

        # Calculate average treatment effect
        ate = np.mean(treatment_effects) if treatment_effects else 0
        p_value = stats.ttest_1samp(treatment_effects, 0).pvalue if treatment_effects else 1.0

        return {
            "effect": ate,
            "p_value": p_value,
            "n_treated": len(treated_idx),
            "method": "matching",
        }

    def estimate_counterfactual(
        self,
        df: pd.DataFrame,
        treatment: str,
        outcome: str,
        treatment_value: float,
        method: str = "linear",
    ) -> Dict[str, Any]:
        """
        Estimate counterfactual outcomes.

        Args:
            df: DataFrame with observational data
            treatment: Name of treatment variable
            outcome: Name of outcome variable
            treatment_value: Value to set treatment to
            method: Method for estimation ('linear', 'rf')

        Returns:
            Dictionary with counterfactual estimates
        """
        # Prepare data
        X = df[[c for c in df.columns if c != outcome]]  # Covariates
        y = df[outcome]

        if method == "rf":
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:  # linear
            X = sm.add_constant(X)
            model = sm.OLS(y, X).fit()

        # Create counterfactual data
        X_cf = X.copy()
        X_cf[treatment] = treatment_value

        # Predict counterfactual
        if method == "rf":
            model.fit(X, y)
            y_cf = model.predict(X_cf)
        else:
            y_cf = model.predict(X_cf)

        # Calculate treatment effect
        ate = np.mean(y_cf - y)

        return {
            "expected_outcome": float(np.mean(y_cf)),
            "treatment_effect": float(ate),
            "method": method,
        }

    def _bootstrap_effect(
        self, df: pd.DataFrame, treatment: str, outcome: str, method: str
    ) -> float:
        """
        Bootstrap a single effect estimate.
        """
        # Sample with replacement
        sample_idx = np.random.choice(len(df), size=len(df), replace=True)
        df_sample = df.iloc[sample_idx]

        # Estimate effect
        if method == "propensity_score":
            effect = self._estimate_with_propensity_score(df_sample, treatment, outcome)
        elif method == "matching":
            effect = self._estimate_with_matching(df_sample, treatment, outcome)
        else:
            effect = self._estimate_with_regression(df_sample, treatment, outcome)

        return effect["effect"]

    def _estimate_with_regression(
        self, df: pd.DataFrame, treatment: str, outcome: str
    ) -> Dict[str, float]:
        """
        Simple regression-based effect estimation.
        """
        X = sm.add_constant(df[[treatment]])
        y = df[outcome]

        model = sm.OLS(y, X).fit()

        return {"effect": model.params[1], "p_value": model.pvalues[1], "method": "regression"}

    def estimate_heterogeneous_effects(
        self, df: pd.DataFrame, treatment: str, outcome: str, effect_modifiers: List[str]
    ) -> Dict[str, Any]:
        """
        Estimate heterogeneous treatment effects.

        Args:
            df: DataFrame with data
            treatment: Name of treatment variable
            outcome: Name of outcome variable
            effect_modifiers: List of variables that modify treatment effect

        Returns:
            Dictionary with heterogeneous effects
        """
        # Prepare data
        X = df[effect_modifiers + [treatment]].copy()
        X = pd.get_dummies(X, columns=effect_modifiers, drop_first=True)

        # Add interaction terms
        for col in effect_modifiers:
            if col in X.columns:  # Check if column exists after one-hot encoding
                X[f"{col}_x_treatment"] = X[col] * X[treatment]

        X = sm.add_constant(X)
        y = df[outcome]

        # Fit model
        model = sm.OLS(y, X).fit()

        # Extract heterogeneous effects
        effects = {}
        for col in effect_modifiers:
            if f"{col}_x_treatment" in model.params:
                effects[col] = {
                    "effect": model.params[f"{col}_x_treatment"],
                    "p_value": model.pvalues[f"{col}_x_treatment"],
                }

        return {
            "overall_effect": model.params[treatment],
            "heterogeneous_effects": effects,
            "model_summary": str(model.summary()),
        }
