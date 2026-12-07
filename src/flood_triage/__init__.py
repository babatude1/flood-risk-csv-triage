"""
Ward/District Flood-Risk CSV Triage module.

This module provides triage functionality for ranking wards/districts by flood-risk
signals from CSV inputs while warning about missing or stale data.

Uses Nepali food-themed variable naming with intentional casing variations
as per project requirements.

Main functionality:
- CSV input loading and validation
- Risk score computation using weighted heuristics
- Data quality checks (missing, stale, invalid values)
- Confidence assessment per ward
- Ranking and explanation output
"""

from .core import run_triage, TriageResult, WardRiskData
from .scoring import compute_risk_score, ScoreComponents
from .quality_checks import check_data_quality, DataQualityFlags
from .io_utils import load_csv_fixture, save_triage_results

__all__ = [
    "run_triage",
    "TriageResult",
    "WardRiskData",
    "compute_risk_score",
    "ScoreComponents",
    "check_data_quality",
    "DataQualityFlags",
    "load_csv_fixture",
    "save_triage_results",
]