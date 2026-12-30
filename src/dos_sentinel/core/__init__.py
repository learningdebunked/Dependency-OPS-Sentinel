# src/dos_sentinel/core/__init__.py
# Core components
import logging

from .analyzer import (
    DependencyGraphAnalyzer,
    ImpactAnalyzer,
    PCAlgorithm,
    RemediationManager,
    TemporalAnalyzer,
)
from .simulation import MicroserviceSimulator
from .thresholding.adaptive_threshold import AdaptiveThreshold

logger = logging.getLogger(__name__)

# Top-level modules supplied by the optional ``viz`` extra (see pyproject.toml).
# Only a missing one of these may disable advanced RCA; any other import error is a
# real bug and is re-raised instead of being hidden.
_VIZ_MODULES = {"matplotlib", "seaborn", "statsmodels", "plotly", "tqdm"}

try:
    from .rca.advanced_rca import AdvancedRCA, AdvancedRCACausal, RCAResult
except ModuleNotFoundError as exc:
    if (exc.name or "").split(".")[0] not in _VIZ_MODULES:
        raise
    logger.debug("Advanced RCA unavailable, install the 'viz' extra: %s", exc)
    AdvancedRCA = AdvancedRCACausal = RCAResult = None

# Name this module exported before it was renamed to AdvancedRCA.
RootCauseAnalyzer = AdvancedRCA

__all__ = [
    # Core exports
    "AdaptiveThreshold",
    "DependencyGraphAnalyzer",
    "TemporalAnalyzer",
    "PCAlgorithm",
    "RemediationManager",
    "ImpactAnalyzer",
    "MicroserviceSimulator",
]

# Add optional exports if available
if AdvancedRCA is not None:
    __all__ += ["AdvancedRCA", "AdvancedRCACausal", "RCAResult", "RootCauseAnalyzer"]
