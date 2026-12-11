"""What ``dos_sentinel.core`` exports, with and without the optional ``viz`` extra."""

import subprocess
import sys
import textwrap

import pytest

import dos_sentinel.core as core


def _run(code: str) -> subprocess.CompletedProcess:
    # A fresh interpreter, so hiding a module cannot leak into other tests.
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_core_exports_simulator():
    assert core.MicroserviceSimulator is not None
    assert "MicroserviceSimulator" in core.__all__


def test_core_does_not_export_test_only_benchmark():
    # PerformanceBenchmark lives in tests/benchmark, not in the package.
    assert not hasattr(core, "PerformanceBenchmark")
    assert "PerformanceBenchmark" not in core.__all__


def test_advanced_rca_exported_when_viz_installed():
    pytest.importorskip("matplotlib")
    pytest.importorskip("statsmodels")
    from dos_sentinel.core.rca.advanced_rca import AdvancedRCA

    assert core.AdvancedRCA is AdvancedRCA
    assert core.RootCauseAnalyzer is AdvancedRCA  # backwards-compatible alias
    for name in ("AdvancedRCA", "AdvancedRCACausal", "RCAResult", "RootCauseAnalyzer"):
        assert name in core.__all__


def test_missing_viz_extra_disables_advanced_rca_quietly():
    result = _run("""
        import sys
        sys.modules["matplotlib"] = None  # behave as if the viz extra is absent
        import dos_sentinel.core as core
        assert core.AdvancedRCA is None
        assert core.RootCauseAnalyzer is None
        assert "AdvancedRCA" not in core.__all__
        assert core.MicroserviceSimulator is not None
        print("ok")
        """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")


def test_missing_required_dependency_is_not_swallowed():
    # scikit-learn is a core dependency; losing it must surface, not silently
    # turn advanced RCA off. advanced_rca imports the viz modules first, so they
    # have to be present for the sklearn import to be the one that fails.
    for mod in ("matplotlib", "seaborn", "statsmodels", "tqdm"):
        pytest.importorskip(mod)
    result = _run("""
        import sys
        sys.modules["sklearn.ensemble"] = None
        import dos_sentinel.core
        """)
    assert result.returncode != 0
    assert "sklearn.ensemble" in result.stderr
