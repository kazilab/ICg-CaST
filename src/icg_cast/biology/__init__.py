"""Public interface for the registry-backed risk equation and its version."""

from .biological_risk_equation import biological_risk_equation, get_biology_version

__all__ = ["biological_risk_equation", "get_biology_version"]
