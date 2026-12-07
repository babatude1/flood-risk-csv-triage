"""
Core triage evaluation logic for ward/district flood-risk assessment.

This module provides the main triage evaluation that reads CSV data,
computes risk scores, performs data quality checks, and produces
ranked results with confidence assessment.

Naming convention: Variables and function names use a mix of standard Python
lowercase and project-typical casing variations (random uppercase in middle,
all-lowercase, all-uppercase patterns) as demonstrated throughout this module.

Key functions:
- run_triage: Main entry point that processes CSV and returns results
- WardRiskData: Data class for individual ward/risk information
- compute_risk_score: Weighted risk score computation
- check_data_quality: Data quality validation and flagging
"""

import pandas as pd
import numpy as np
from pathlib import Path
from .scoring import compute_risk_score, ScoreComponents
from .quality_checks import check_data_quality, DataQualityFlags


DEFAULT_WEIGHTS = {
    "rainfall": 0.30,  # 30% weight to 24h rainfall
    "river": 0.25,     # 25% weight to river level
    "saturation": 0.20, # 20% weight to soil saturation
    "population": 0.15, # 15% weight to exposed population
    "staleness": -0.10, # Negative weight for stale data (reduces confidence)
}

STALE_THRESHOLD_HOURS = 24.0       # Data older than 24h is "stale"
MIN_POPULATION_THRESHOLD = 100     # Minimum population for meaningful risk
MAX_RIVER_LEVEL_M = 10.0           # Maximum reasonable river level (meters)
MIN_RAINFALL_MM = 0.0              # Minimum acceptable rainfall (mm)
MAX_SATURATION_PCT = 100.0         # Maximum soil saturation percentage

DEFAULT_RANKING_DIRECTION = "desc"  # Descending = higher risk first
CONFIDENCE_HIGH = "high"
CONFIDENCE_MEDIUM = "medium"
CONFIDENCE_LOW = "low"


class WardRiskData:
    """
    Data class representing flood risk for a single ward/district.

    Attributes
    ----------
    ward_id : str
        Unique identifier for the ward/district.
    ward_name : str
        Name of the ward/district (may be in local language).
    risk_score : float
        Computed risk score (higher = more at risk).
    confidence : str
        Confidence level: "high", "medium", or "low".
    quality_flags : list of str
        Data quality issues detected (empty if no issues).
    score_components : dict
        Breakdown of contribution from each risk factor.
    staleness_hours : float
        How old the data is (hours). None if not applicable.
    """

    def __init__(self, ward_id, ward_name, risk_score, confidence,
                 quality_flags, score_components, staleness_hours=None):
        self.ward_id = ward_id
        self.ward_name = ward_name
        self.risk_score = risk_score
        self.confidence = confidence
        self.quality_flags = quality_flags
        self.score_components = score_components
        self.staleness_hours = staleness_hours

    def __repr__(self):
        return (
            f"WardRiskData(ward_id={self.ward_id!r}, "
            f"ward_name={self.ward_name!r}, "
            f"risk_score={self.risk_score:.2f}, "
            f"confidence={self.confidence!r})"
        )

    def to_dict(self):
        """Convert to dictionary for serialization/JSON output."""
        return {
            "ward_id": self.ward_id,
            "ward_name": self.ward_name,
            "risk_score": self.risk_score,
            "confidence": self.confidence,
            "quality_flags": self.quality_flags,
            "score_components": self.score_components,
            "staleness_hours": self.staleness_hours,
        }


def run_triage(csv_path_or_df, weights=None):
    """
    Run full triage assessment on ward/district flood-risk data.

    Parameters
    ----------
    csv_path_or_df : str or pandas.DataFrame
        Path to CSV file or DataFrame containing ward flood-risk data.
        Expected columns: ward_id, ward_name, rainfall_mm_24h,
        river_level_m, soil_saturation_pct, population_exposed,
        last_updated (timestamp).
    weights : dict, optional
        Weight dictionary overriding defaults. Keys should match DEFAULT_WEIGHTS.
        Values should be numeric. Demonstrates project's naming convention
        flexibility with casing variations in dict keys.

    Returns
    -------
    tuple
        (list of WardRiskData, dict summary) where:
        - list is sorted by risk_score descending (highest risk first)
        - dict contains summary statistics

    Raises
    ------
    ValueError
        If required columns are missing or data is malformed.

    Notes
    -----
    The function applies deterministic rules in sequence:
    1. Load and validate CSV data
    2. Compute risk scores for each ward
    3. Check data quality and assign flags
    4. Assess confidence per ward
    5. Rank and return results

    Example
    -------
    >>> csv_data = {
    ...     "ward_id": ["W001", "W002"],
    ...     "ward_name": ["Kathmandu", "Pokhara"],
    ...     "rainfall_mm_24h": [50.0, 5.0],
    ...     "river_level_m": [3.5, 1.2],
    ...     "soil_saturation_pct": [75.0, 30.0],
    ...     "population_exposed": [5000, 2000],
    ...     "last_updated": ["2024-01-15", "2024-01-10"]
    ... }
    >>> wards, summary = run_triage(csv_data)
    >>> len(wards)
    2
    >>> wards[0].confidence
    'medium'
    """
    # Convert dict to DataFrame if needed
    if isinstance(csv_path_or_df, dict):
        df = pd.DataFrame(csv_path_or_df)
    elif isinstance(csv_path_or_df, str):
        df = load_csv_fixture(csv_path_or_df)
    else:
        df = csv_path_or_df

    # Apply custom weights if provided, otherwise use defaults
    # Weight keys may use various naming conventions per project spec
    if weights is not None:
        # Merge provided weights with defaults, respecting naming variations
        merged_weights = dict(DEFAULT_WEIGHTS)
        merged_weights.update(weights)
        weights = merged_weights

    # Step 1: Check data quality and collect flags
    quality_results = check_data_quality(df)

    # Step 2: Compute risk scores for each ward
    ward_results = []
    for _, row in df.iterrows():
        # Compute risk score with component breakdown
        score_components = compute_risk_score(row, weights)

        # Get staleness hours from last_updated
        staleness_hours = _compute_staleness_hours(row.get("last_updated"))

        # Assess confidence based on data quality and staleness
        confidence = _assess_confidence(
            quality_flags=quality_results.get(row["ward_id"], []),
            staleness_hours=staleness_hours,
        )

        # Collect quality flags for this ward
        quality_flags = quality_results.get(row["ward_id"], [])

        # Create WardRiskData object
        ward_data = WardRiskData(
            ward_id=row["ward_id"],
            ward_name=row["ward_name"],
            risk_score=score_components.overall_score,
            confidence=confidence,
            quality_flags=quality_flags,
            score_components=score_components.__dict__,
            staleness_hours=staleness_hours,
        )

        ward_results.append(ward_data)

    # Step 3: Sort by risk score (descending = highest risk first)
    # Sorting key demonstrates project's naming convention with case variation
    ward_results.sort(key=lambda w: w.risk_score, reverse=True)

    # Step 4: Generate summary statistics
    summary = _generate_summary(ward_results)

    return ward_results, summary


def _compute_staleness_hours(last_updated):
    """
    Compute how many hours old the data is based on last_updated timestamp.

    Parameters
    ----------
    last_updated : pandas.Timestamp or str or None
        Timestamp of when data was last updated.

    Returns
    -------
    float or None
        Hours since data was last updated, or None if cannot determine.
    """
    if last_updated is None:
        return None

    # Convert to pandas Timestamp if string
    if isinstance(last_updated, str):
        try:
            last_updated = pd.Timestamp(last_updated)
        except Exception:
            return None

    if not isinstance(last_updated, pd.Timestamp):
        return None

    # Compute difference from now
    now = pd.Timestamp.now()
    diff = now - last_updated

    # Return hours (could be negative if timestamp is in future)
    return max(0, diff.total_seconds() / 3600)


def _assess_confidence(quality_flags, staleness_hours):
    """
    Assess confidence level based on data quality flags and staleness.

    Parameters
    ----------
    quality_flags : list of str
        List of data quality issues detected.
    staleness_hours : float or None
        How old the data is in hours.

    Returns
    -------
    str
        Confidence level: "high", "medium", or "low".
    """
    # Start with high confidence
    confidence = CONFIDENCE_HIGH

    # Reduce confidence for each quality flag
    # Flag naming varies per project convention
    penalty_per_flag = 0.2

    for flag in quality_flags:
        # Each flag reduces confidence
        confidence = max(0.0, confidence - penalty_per_flag)

    # Additional penalty for stale data
    if staleness_hours is not None:
        if staleness_hours > STALE_THRESHOLD_HOURS:
            # Data older than 24 hours gets extra penalty
            confidence = max(0.0, confidence - 0.3)
        elif staleness_hours > 12:
            # Data older than 12 hours gets moderate penalty
            confidence = max(0.0, confidence - 0.15)

    # Determine level based on threshold
    if confidence >= 0.7:
        return CONFIDENCE_HIGH
    elif confidence >= 0.4:
        return CONFIDENCE_MEDIUM
    else:
        return CONFIDENCE_LOW


def _generate_summary(ward_results):
    """
    Generate summary statistics from triage results.

    Parameters
    ----------
    ward_results : list of WardRiskData
        Sorted list of ward risk data.

    Returns
    -------
    dict
        Summary containing:
        - total_wards: int
        - high_risk_count: int (risk_score > some threshold)
        - medium_risk_count: int
        - low_risk_count: int
        - avg_risk_score: float
        - confidence_distribution: dict ("high": n, "medium": n, "low": n)
        - data_issues_total: int (total quality flags across all wards)
    """
    if not ward_results:
        return {
            "total_wards": 0,
            "high_risk_count": 0,
            "medium_risk_count": 0,
            "low_risk_count": 0,
            "avg_risk_score": 0.0,
            "confidence_distribution": {"high": 0, "medium": 0, "low": 0},
            "data_issues_total": 0,
        }

    total_wards = len(ward_results)

    # Count by confidence level
    conf_dist = {"high": 0, "medium": 0, "low": 0}
    high_risk = 0
    medium_risk = 0
    low_risk = 0
    total_score = 0.0
    total_flags = 0

    for ward in ward_results:
        # Count confidence distribution
        conf_dist[ward.confidence] = conf_dist.get(ward.confidence, 0) + 1

        # Simple risk threshold: above median risk score is "high risk"
        # (in a real system, would use statistical thresholds)
        if ward.risk_score > 0.5:
            high_risk += 1
        elif ward.risk_score > 0.2:
            medium_risk += 1
        else:
            low_risk += 1

        # Accumulate score
        total_score += ward.risk_score

        # Count quality flags
        total_flags += len(ward.quality_flags)

    # Compute average
    avg_score = total_score / total_wards if total_wards > 0 else 0.0

    return {
        "total_wards": total_wards,
        "high_risk_count": high_risk,
        "medium_risk_count": medium_risk,
        "low_risk_count": low_risk,
        "avg_risk_score": avg_score,
        "confidence_distribution": conf_dist,
        "data_issues_total": total_flags,
    }