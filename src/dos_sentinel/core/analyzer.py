import logging
import subprocess
import time
from collections import defaultdict, deque
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

from .causal.pc_algorithm import PCAlgorithm  # noqa: F401  (re-exported)
from .thresholding.adaptive_threshold import AdaptiveThreshold

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class TemporalAnalyzer(nn.Module):
    """Temporal pattern analyzer using LSTM with attention."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0,
            bidirectional=True,
        )
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim * 2, num_heads=4, dropout=0.2)
        self.output = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, input_dim]
        lstm_out, _ = self.lstm(x)  # [batch_size, seq_len, hidden_dim*2]

        # Self-attention
        attn_out, _ = self.attention(
            lstm_out.transpose(0, 1),  # [seq_len, batch_size, hidden_dim*2]
            lstm_out.transpose(0, 1),
            lstm_out.transpose(0, 1),
        )
        attn_out = attn_out.transpose(0, 1)  # [batch_size, seq_len, hidden_dim*2]

        # Use last time step for scoring
        return self.output(attn_out[:, -1, :]).squeeze(-1)  # [batch_size]


class RemediationManager:
    """
    Implements Algorithm 3: Guarded Remediation with Rollback.
    Manages execution of remediation actions with safety mechanisms.
    """

    def __init__(self, timeout: float = 300.0, max_attempts: int = 3):
        """
        Initialize the remediation manager.

        Args:
            timeout: Maximum time to wait for action verification (seconds)
            max_attempts: Maximum number of remediation attempts
        """
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.action_history = []
        self.logger = logging.getLogger(f"{__name__}.RemediationManager")

    def execute_remediation(self, incident: Dict[str, Any], actions: List[Dict[str, Any]]) -> bool:
        """
        Execute remediation actions with rollback on failure.

        Implements Algorithm 3: Guarded Remediation with Rollback

        Args:
            incident: Dictionary containing incident details
            actions: List of action dictionaries with keys:
                    - name: str - Action name
                    - priority: int - Lower numbers execute first
                    - preconditions: Callable[[Dict], bool] - Checks if action is applicable
                    - execute: Callable - Function to execute the action
                    - verify: Callable[[Dict], bool] - Verifies if action was successful
                    - rollback: Callable - Function to rollback the action

        Returns:
            bool: True if any action was successful, False otherwise
        """
        # Sort actions by priority (ascending)
        sorted_actions = sorted(actions, key=lambda x: x.get("priority", 0))

        for attempt in range(self.max_attempts):
            for action in sorted_actions:
                # Check preconditions (Algorithm 3, line 2)
                if not action.get("preconditions", lambda x: True)(incident):
                    self.logger.debug(f"Skipping {action['name']} - preconditions not met")
                    continue

                self.logger.info(
                    f"Attempting remediation with {action['name']} (attempt {attempt + 1}/{self.max_attempts})"
                )

                try:
                    # Save state before execution (Algorithm 3, line 3)
                    snapshot = self._save_state()

                    # Log the action
                    self.action_history.append(
                        {
                            "action": action["name"],
                            "timestamp": datetime.now(),
                            "incident": incident,
                            "attempt": attempt + 1,
                        }
                    )

                    # Execute action (Algorithm 3, line 4)
                    action["execute"](incident)

                    # Wait for system to stabilize (Algorithm 3, line 5)
                    time.sleep(min(5, self.timeout / 10))  # Initial short delay

                    # Verify success with timeout (Algorithm 3, line 6)
                    success = self._verify_with_timeout(
                        lambda: action.get("verify", lambda x: True)(incident), timeout=self.timeout
                    )

                    if success:  # Algorithm 3, line 7
                        self.logger.info(f"Remediation successful with {action['name']}")
                        return True

                    # If we get here, verification failed - rollback (Algorithm 3, line 9)
                    self.logger.warning(f"Remediation failed, rolling back {action['name']}")
                    if "rollback" in action:
                        action["rollback"]()
                    self._restore_state(snapshot)  # Algorithm 3, line 9

                    # Log failure (Algorithm 3, line 10)
                    self.logger.error(f"Remediation attempt failed: {action['name']}")

                except Exception as e:
                    self.logger.error(f"Error during remediation {action['name']}: {str(e)}")
                    if "rollback" in action:
                        try:
                            action["rollback"]()
                        except Exception as rollback_error:
                            self.logger.error(f"Error during rollback: {str(rollback_error)}")
                    self._restore_state(snapshot)

        self.logger.error("All remediation attempts failed")
        return False  # All attempts failed (Algorithm 3, line 14)

    def _verify_with_timeout(
        self, verify_fn: Callable[[], bool], timeout: float, check_interval: float = 1.0
    ) -> bool:
        """Run verification with timeout."""
        start_time = time.time()
        while time.time() - start_time < timeout:
            if verify_fn():
                return True
            time.sleep(check_interval)
        return False

    def _save_state(self) -> Dict:
        """Save current system state for potential rollback."""
        # Implementation depends on your system
        return {
            "timestamp": datetime.now(),
            # Add any relevant system state here
        }

    def _restore_state(self, snapshot: Dict) -> None:
        """Restore system state from snapshot."""
        # Implementation depends on your system
        pass


class DependencyGraphAnalyzer(nn.Module):
    """
    Implements Algorithm 1: Real-time Anomaly Detection with graph-based analysis.

    Can use either standard GATv2Conv or specialized graph models from graph_models.py

    Automated remediation is **off by default**. When ``auto_remediate`` is False,
    detected anomalies are reported but no remediation action is executed. Enable it
    only after registering actions you have reviewed (see ``remediation_actions`` and
    ``example_systemd_restart_action``).
    """

    def __init__(
        self,
        num_nodes: int,
        input_dim: int,
        window_size: int = 60,
        hidden_dim: int = 128,
        num_heads: int = 4,
        alpha: float = 0.7,
        use_specialized_gat: bool = False,
        auto_remediate: bool = False,
        remediation_actions: Optional[List[Dict]] = None,
        min_anomaly_score: float = 0.0,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.window_size = window_size
        self.min_anomaly_score = min_anomaly_score
        self.alpha = alpha
        self.use_specialized_gat = use_specialized_gat
        self.auto_remediate = auto_remediate

        # Graph attention network - use specialized or standard
        if use_specialized_gat:
            try:
                from .graph_models import SpecializedGATv2

                self.gat1 = SpecializedGATv2(
                    in_channels=input_dim,
                    hidden_channels=hidden_dim // num_heads,
                    out_channels=hidden_dim,
                    num_heads=num_heads,
                    dropout=0.2,
                )
                self.gat2 = SpecializedGATv2(
                    in_channels=hidden_dim,
                    hidden_channels=hidden_dim // num_heads,
                    out_channels=hidden_dim,
                    num_heads=1,
                    dropout=0.2,
                )
                logger.info("Using SpecializedGATv2 for graph analysis")
            except ImportError:
                logger.warning("SpecializedGATv2 not available, falling back to standard GATv2Conv")
                self.use_specialized_gat = False
                self.gat1 = GATv2Conv(input_dim, hidden_dim, heads=num_heads, dropout=0.2)
                self.gat2 = GATv2Conv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False)
        else:
            self.gat1 = GATv2Conv(input_dim, hidden_dim, heads=num_heads, dropout=0.2)
            self.gat2 = GATv2Conv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False)

        # Temporal analysis
        self.temporal_analyzer = TemporalAnalyzer(input_dim)

        # Adaptive thresholding over the recent distribution of all services' scores:
        # at least 30 steps of history, flagging starts after 10 steps of warm-up
        self.thresholder = AdaptiveThreshold(
            window_size=max(window_size, 30) * num_nodes, warmup_period=10 * num_nodes
        )

        # Causal analysis
        self.pc_algorithm = PCAlgorithm()

        # Remediation
        # No actions are registered by default: remediation commands are environment
        # specific and must be supplied (and reviewed) by the operator.
        self.remediation_manager = RemediationManager()
        self.remediation_actions = list(remediation_actions or [])
        if self.auto_remediate and not self.remediation_actions:
            logger.warning("auto_remediate is enabled but no remediation actions are registered")

        # Buffers
        self.metrics_buffer = deque(maxlen=window_size)
        self.anomaly_scores = deque(maxlen=window_size)

        # Output layer
        self.scorer = nn.Linear(hidden_dim, 1)

        # Per-feature normalization statistics. Saved in the state dict, so a trained
        # checkpoint normalizes raw metrics the same way it was trained.
        self.register_buffer("feature_mean", torch.zeros(input_dim))
        self.register_buffer("feature_std", torch.ones(input_dim))

    @staticmethod
    def example_systemd_restart_action(service_name: str) -> Dict:
        """
        Build an example remediation action that restarts a systemd unit.

        This is **not** registered by default. It runs ``systemctl`` on the host, so only
        pass it to ``remediation_actions`` after reviewing it for your environment.
        """
        return {
            "name": f"restart_{service_name}",
            "priority": 1,
            "preconditions": lambda x: any(
                "service_failure" in str(rc) for rc in x.get("root_causes", [])
            ),
            "execute": lambda x: subprocess.run(["systemctl", "restart", service_name], check=True),
            "verify": lambda x: subprocess.run(
                ["systemctl", "is-active", service_name], stdout=subprocess.PIPE
            ).returncode
            == 0,
            "rollback": lambda: subprocess.run(["systemctl", "start", service_name]),
        }

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, metadata: Optional[Dict] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Process a new batch of metrics through the analyzer.
        Implements Algorithm 1: Real-time Anomaly Detection
        """
        # Update metrics buffer (Algorithm 1, lines 2-6)
        self._update_metrics(x, metadata)

        if len(self.metrics_buffer) < 2:
            return self._get_default_output(x.device)

        # Temporal (Algorithm 1, line 8) and graph (line 10) analysis over the window,
        # combined into one probability per service (line 12)
        window = torch.as_tensor(
            np.stack(self.metrics_buffer, axis=1), dtype=x.dtype, device=x.device
        )  # [num_nodes, time, features], already normalized
        temporal_scores, graph_scores, logits = self.score_windows(window.unsqueeze(0), edge_index)
        temporal_scores, graph_scores = temporal_scores[0], graph_scores[0]
        combined_scores = torch.sigmoid(logits[0])
        self.anomaly_scores.append(combined_scores.detach().cpu().numpy())

        # Get adaptive threshold (Algorithm 1, line 13)
        threshold = self._compute_threshold(combined_scores, metadata)

        # Detect anomalies (Algorithm 1, lines 14-16)
        # (with an optional probability floor so near-zero noise isn't flagged)
        is_anomaly = combined_scores > max(threshold, self.min_anomaly_score)

        # Perform root cause analysis if anomalies detected
        root_causes = []
        if is_anomaly.any():
            root_causes = self._identify_root_causes(
                combined_scores, edge_index, candidates=is_anomaly
            )

            # Attempt remediation only when explicitly enabled
            if self.auto_remediate and self.remediation_actions:
                incident = {
                    "scores": combined_scores,
                    "root_causes": root_causes,
                    "temporal_scores": temporal_scores,
                    "graph_scores": graph_scores,
                    "threshold": threshold,
                    "metadata": metadata or {},
                }
                self.remediation_manager.execute_remediation(incident, self.remediation_actions)

        return {
            "scores": combined_scores,
            "temporal_scores": temporal_scores,
            "graph_scores": graph_scores,
            "is_anomaly": is_anomaly,
            "threshold": threshold,
            "root_causes": root_causes,
        }

    def _get_default_output(self, device) -> Dict[str, torch.Tensor]:
        """Return default output when not enough data is available."""
        return {
            "scores": torch.zeros(self.num_nodes, device=device),
            "temporal_scores": torch.zeros(self.num_nodes, device=device),
            "graph_scores": torch.zeros(self.num_nodes, device=device),
            "is_anomaly": torch.zeros(self.num_nodes, dtype=torch.bool, device=device),
            "threshold": 0.0,
            "root_causes": [],
        }

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Scale raw metrics with the stored per-feature mean and standard deviation."""
        return (x - self.feature_mean) / self.feature_std

    def score_windows(
        self, windows: torch.Tensor, edge_index: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Score a batch of normalized metric windows. Used by ``forward`` and for training.

        Args:
            windows: ``[batch, num_nodes, time, features]`` normalized metrics.
            edge_index: ``[2, num_edges]`` dependency edges for one graph.

        Returns:
            ``(temporal_logits, graph_logits, combined_logits)``, each ``[batch, num_nodes]``.
            ``combined = alpha * temporal + (1 - alpha) * graph`` (Algorithm 1, line 12).
        """
        batch, num_nodes, time, features = windows.shape

        # Temporal: BiLSTM + attention over each service's own history
        temporal = self.temporal_analyzer(windows.reshape(batch * num_nodes, time, features))
        temporal = temporal.reshape(batch, num_nodes)

        # Graph: GAT over the latest snapshot; batch graphs by offsetting node indices
        latest = windows[:, :, -1, :].reshape(batch * num_nodes, features)
        offsets = torch.arange(batch, device=edge_index.device).repeat_interleave(
            edge_index.shape[1]
        )
        batched_edges = edge_index.repeat(1, batch) + offsets * num_nodes
        graph = self._compute_graph_scores(latest, batched_edges).reshape(batch, num_nodes)

        combined = self.alpha * temporal + (1 - self.alpha) * graph
        return temporal, graph, combined

    def _update_metrics(self, x: torch.Tensor, metadata: Optional[Dict] = None) -> None:
        """Normalize the new snapshot and append it to the sliding window."""
        self.metrics_buffer.append(self.normalize(x).detach().cpu().numpy())

    def _compute_graph_scores(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute graph-based anomaly scores using GAT."""
        x = F.elu(self.gat1(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.gat2(x, edge_index)
        return self.scorer(x).squeeze(-1)

    def _compute_threshold(self, scores: torch.Tensor, metadata: Optional[Dict] = None) -> float:
        """
        Compute the adaptive threshold (median + lambda * MAD, adjusted for context).

        Returns ``inf`` during the thresholder's warm-up period, so nothing is flagged
        until enough history exists. Pass ``metadata={"is_deployment": True}`` to relax
        the threshold right after a deployment.
        """
        metadata = metadata or {}
        timestamp = metadata.get("timestamp") or datetime.now()
        if metadata.get("is_deployment"):
            self.thresholder.update_context(timestamp, is_deployment=True)
        # Feed every service's score, so the threshold reflects how scores are normally
        # distributed across services. (Tracking only the per-step maximum drove the
        # threshold to ~1 whenever any service was in an incident, so nothing was flagged.)
        result = {}
        for value in scores.detach().flatten().tolist():
            result = self.thresholder.update(value, timestamp=timestamp)
        threshold = result.get("threshold")
        return float("inf") if threshold is None else float(threshold)

    def _identify_root_causes(
        self,
        anomaly_scores: torch.Tensor,
        edge_index: torch.Tensor,
        candidates: Optional[torch.Tensor] = None,
    ) -> List[Tuple[int, float]]:
        """
        Enhanced Root Cause Analysis with correlation analysis.
        Implements Algorithm 2: Multi-Signal Correlation for RCA.

        Args:
            candidates: Optional boolean mask of anomalous services. As in Algorithm 2
                ("for each anomaly a in A"), only these are ranked; all services still
                take part in building the causal graph.
        """
        if len(self.metrics_buffer) < 2:
            return []

        # Convert metrics buffer to numpy array [num_nodes, time_steps, features]
        metrics = np.stack(self.metrics_buffer, axis=1)

        # Convert edge_index to adjacency matrix
        adj_matrix = torch.zeros((self.num_nodes, self.num_nodes), device=edge_index.device)
        adj_matrix[edge_index[0], edge_index[1]] = 1.0
        adj_matrix = adj_matrix.cpu().numpy()

        # 1. Compute temporal correlation matrix
        temporal_corr = self._compute_temporal_correlation(metrics)

        # 2. Compute spatial correlation from graph structure
        spatial_corr = self._compute_spatial_correlation(adj_matrix)

        # 3. Combine correlations
        combined_corr = temporal_corr * spatial_corr

        # 4. Build causal graph with PC algorithm
        causal_graph = self._build_causal_graph(metrics, combined_corr)

        # 5. Enhanced root cause scoring
        ranked = self._enhanced_root_cause_scoring(
            anomaly_scores, causal_graph, metrics, top_k=len(anomaly_scores)
        )
        if candidates is not None:
            allowed = set(torch.nonzero(candidates).flatten().tolist())
            ranked = [(node, score) for node, score in ranked if node in allowed]
        root_causes = ranked[:5]

        return root_causes

    def _enhanced_root_cause_scoring(
        self,
        anomaly_scores: torch.Tensor,
        causal_graph: nx.DiGraph,
        metrics: np.ndarray,
        top_k: int = 5,
    ) -> List[Tuple[int, float]]:
        """
        Enhanced root cause scoring with:
        1. Causal impact (in-degree - out-degree)
        2. Anomaly score magnitude
        3. Correlation with other anomalies
        """
        scores = {}
        anomaly_scores_np = anomaly_scores.detach().cpu().numpy()

        # Calculate correlation between all pairs of time series
        n_nodes, n_timesteps, n_features = metrics.shape
        flat_metrics = metrics.reshape(n_nodes, -1)
        correlation_matrix = np.corrcoef(flat_metrics)

        for node in causal_graph.nodes():
            # 1. Causal impact
            in_degree = causal_graph.in_degree(node)
            out_degree = causal_graph.out_degree(node)
            causal_impact = in_degree - out_degree

            # 2. Anomaly score
            anomaly_score = anomaly_scores_np[node]

            # 3. Correlation with other anomalies
            correlation_sum = 0
            for other_node in range(n_nodes):
                if other_node != node and anomaly_scores_np[other_node] > 0.5:  # Threshold
                    correlation_sum += abs(correlation_matrix[node, other_node])

            # 4. Combine factors
            score = 0.4 * causal_impact + 0.4 * anomaly_score + 0.2 * correlation_sum

            scores[node] = score

        # Return the top-k root causes
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    def _compute_temporal_correlation(self, metrics: np.ndarray) -> np.ndarray:
        """Compute temporal correlation between all pairs of nodes."""
        n_nodes = metrics.shape[0]
        flat_metrics = metrics.reshape(n_nodes, -1)
        return np.corrcoef(flat_metrics)

    def _compute_spatial_correlation(self, adj_matrix: np.ndarray) -> np.ndarray:
        """Compute spatial correlation from adjacency matrix."""
        # Normalize by out-degree
        out_degree = adj_matrix.sum(axis=1, keepdims=True)
        out_degree[out_degree == 0] = 1  # Avoid division by zero
        return adj_matrix / out_degree

    def _build_causal_graph(self, metrics: np.ndarray, adj_matrix: np.ndarray) -> nx.DiGraph:
        """Build causal graph using PC algorithm with spatial constraints."""
        # PC expects [samples, variables]: each service is a variable and every
        # (time step, feature) observation is a sample.
        data = metrics.reshape(metrics.shape[0], -1).T

        # Run PC algorithm
        self.pc_algorithm.fit(data)
        causal_graph = self.pc_algorithm.get_causal_graph()

        # Constrain with known dependencies
        known_edges = set(zip(*np.where(adj_matrix > 0)))
        edges_to_remove = [
            (u, v)
            for u, v in causal_graph.edges()
            if (u, v) not in known_edges and (v, u) in known_edges
        ]
        causal_graph.remove_edges_from(edges_to_remove)

        return causal_graph

    def reset(self) -> None:
        """Reset the analyzer's state."""
        self.metrics_buffer.clear()
        self.anomaly_scores.clear()
        self.thresholder.reset()


class ImpactAnalyzer:
    """
    Analyzes the impact of anomalies and provides severity scoring and recommendations.
    """

    def __init__(self):
        """Initialize the impact analyzer with severity thresholds."""
        self.severity_thresholds = {"critical": 0.9, "high": 0.7, "medium": 0.5, "low": 0.0}

    def analyze_impact(
        self,
        anomaly_scores: np.ndarray,
        root_cause_probs: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Analyze the impact of detected anomalies.

        Args:
            anomaly_scores: Array of anomaly scores for each component
            root_cause_probs: Array of root cause probabilities
            metadata: Optional metadata about the components and context

        Returns:
            Dictionary containing:
                - severity: Overall severity level (critical/high/medium/low)
                - anomaly_score: Maximum anomaly score
                - root_cause_confidence: Maximum root cause probability
                - recommendations: List of recommended actions
                - affected_components: List of affected component names
        """
        metadata = metadata or {}

        # Get maximum scores
        max_anomaly_score = float(np.max(anomaly_scores))
        max_root_cause_prob = float(np.max(root_cause_probs))

        # Determine severity based on thresholds
        severity = self._determine_severity(max_anomaly_score)

        # Generate recommendations based on severity and metadata
        recommendations = self._generate_recommendations(
            severity=severity,
            anomaly_score=max_anomaly_score,
            root_cause_prob=max_root_cause_prob,
            metadata=metadata,
        )

        # Identify affected components
        affected_components = []
        if "component" in metadata:
            affected_components.append(metadata["component"])

        return {
            "severity": severity,
            "anomaly_score": max_anomaly_score,
            "root_cause_confidence": max_root_cause_prob,
            "recommendations": recommendations,
            "affected_components": affected_components,
            "timestamp": metadata.get("timestamp", datetime.now().isoformat()),
        }

    def _determine_severity(self, anomaly_score: float) -> str:
        """
        Determine severity level based on anomaly score.

        Args:
            anomaly_score: Anomaly score (0.0 to 1.0)

        Returns:
            Severity level string
        """
        if anomaly_score >= self.severity_thresholds["critical"]:
            return "critical"
        elif anomaly_score >= self.severity_thresholds["high"]:
            return "high"
        elif anomaly_score >= self.severity_thresholds["medium"]:
            return "medium"
        else:
            return "low"

    def _generate_recommendations(
        self, severity: str, anomaly_score: float, root_cause_prob: float, metadata: Dict[str, Any]
    ) -> List[str]:
        """
        Generate actionable recommendations based on severity and context.

        Args:
            severity: Severity level
            anomaly_score: Anomaly score
            root_cause_prob: Root cause probability
            metadata: Additional context

        Returns:
            List of recommendation strings
        """
        recommendations = []

        # No recommendations for low severity
        if severity == "low":
            return recommendations

        # Critical severity recommendations
        if severity == "critical":
            recommendations.append("URGENT: Immediate investigation required")

            if metadata.get("can_rollback", False):
                recommendations.append("Consider rollback of recent changes")

            if metadata.get("has_redundancy", False):
                recommendations.append("Failover to redundant systems if available")
            else:
                recommendations.append("Scale up resources to handle increased load")

            recommendations.append("Notify on-call team immediately")
            recommendations.append("Prepare incident response plan")

        # High severity recommendations
        elif severity == "high":
            recommendations.append("Investigation required within 15 minutes")

            if root_cause_prob > 0.8:
                recommendations.append(
                    "High confidence root cause identified - focus remediation efforts"
                )

            if metadata.get("can_rollback", False):
                recommendations.append("Prepare rollback plan as contingency")

            recommendations.append("Monitor dependent services for cascading effects")
            recommendations.append("Increase logging verbosity for affected components")

        # Medium severity recommendations
        elif severity == "medium":
            recommendations.append("Monitor situation closely")
            recommendations.append("Review recent changes and deployments")

            if anomaly_score > 0.6:
                recommendations.append("Consider scaling resources preemptively")

            recommendations.append("Check for correlated anomalies in dependent services")

        return recommendations
