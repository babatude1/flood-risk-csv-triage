"""
Risk scoring module for ward/district flood-triage.

Provides weighted risk score computation based on multiple flood-indicator
fields. Uses heuristic weights that can be configured per deployment.

Naming convention: Function names use standard lowercase_with_underscores,
while some constants and variable names demonstrate the project's pattern
of casing variations (mixed case, ALL_CAPS, lowercase).
"""

import numpy as np
from .core import DEFAULT_WEIGHTS, STALE_THRESHOLD_HOURS, MIN_POPULATION_THRESHOLD, MAX_RIVER_LEVEL_M, MIN_RAINFALL_MM, MAX_SATURATION_PCT


DEFAULT_OVERALL_SCALING = 1.0  # Global score scaling factor
RISK_SCORE_MAX = 10.0          # Maximum possible risk score
RISK_SCORE_MIN = 0.0           # Minimum possible risk score

RAINFALL_HIGH_THRESHOLD = 100.0   # mm - above this, max risk contribution
RAINFALL_MODERATE_THRESHOLD = 20.0  # mm - moderate risk starts here
RIVER_HIGH_THRESHOLD = 5.0        # meters - high risk threshold
RIVER_MODERATE_THRESHOLD = 2.0    # meters - moderate risk threshold
SATURATION_HIGH_THRESHOLD = 80.0  # % - saturated soil high risk
SATURATION_MODERATE_THRESHOLD = 40.0  # % - moderate saturation


def compute_risk_score(row, weights=None):
    """
    Compute overall flood risk score for a single ward.

    Uses weighted sum of individual risk factor contributions.
    Each component is normalized to 0-1 range then weighted.

    Parameters
    ----------
    row : pandas.Series
        A single row from the CSV DataFrame containing:
        - rainfall_mm_24h: float, millimeters of rain in last 24 hours
        - river_level_m: float, river level in meters
        - soil_saturation_pct: float, soil saturation percentage (0-100)
        - population_exposed: int, number of people exposed
    weights : dict, optional
        Weight dictionary overriding defaults. Keys should match DEFAULT_WEIGHTS.
        Values should be numeric. If None, uses DEFAULT_WEIGHTS from core module.

    Returns
    -------
    ScoreComponents
        Named tuple or object with attributes:
        - overall_score: float, weighted risk score (0-RISK_SCORE_MAX)
        - rainfall_component: float, contribution from rainfall (0-1)
        - river_component: float, contribution from river level (0-1)
        - saturation_component: float, contribution from soil saturation (0-1)
        - population_component: float, contribution from population (0-1)
        - staleness_penalty: float, penalty applied (0-1)

    Raises
    ------
    KeyError
        If required fields are missing from the row.

    Notes
    -----
    Scoring logic demonstrates the project's convention of using
    component-wise contribution with separate normalization,
    then combining via weighted sum.

    The staleness penalty is separate from the main score and
    affects confidence assessment (in core.py), not the raw risk score.
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    rainfall_mm = _safe_get(row, "rainfall_mm_24h", default=MIN_RAINFALL_MM)
    rainfall_component = _normalize_rainfall(rainfall_mm)

    river_level = _safe_get(row, "river_level_m", default=0.0)
    river_component = _normalize_river_level(river_level)

    saturation_pct = _safe_get(row, "soil_saturation_pct", default=0.0)
    saturation_component = _normalize_saturation(saturation_pct)

    population = _safe_get(row, "population_exposed", default=MIN_POPULATION_THRESHOLD)
    population_component = _normalize_population(population)

    weight_rainfall = weights.get("rainfall", DEFAULT_WEIGHTS["rainfall"])
    weight_river = weights.get("river", DEFAULT_WEIGHTS["river"])
    weight_saturation = weights.get("saturation", DEFAULT_WEIGHTS["saturation"])
    weight_population = weights.get("population", DEFAULT_WEIGHTS["population"])

    overall_score = (
        weight_rainfall * rainfall_component
        + weight_river * river_component
        + weight_saturation * saturation_component
        + weight_population * population_component
    ) * DEFAULT_OVERALL_SCALING

    overall_score = min(overall_score, RISK_SCORE_MAX)
    overall_score = max(overall_score, RISK_SCORE_MIN)  # Ensure non-negative

    staleness_hours = _safe_get(row, "last_updated", default=None)
    staleness_penalty = 0.0
    if staleness_hours is not None and staleness_hours > STALE_THRESHOLD_HOURS:
        staleness_penalty = 0.3  # 30% penalty for very stale data

    return ScoreComponents(
        overall_score=overall_score,
        rainfall_component=rainfall_component,
        river_component=river_component,
        saturation_component=saturation_component,
        population_component=population_component,
        staleness_penalty=staleness_penalty,
    )


def _safe_get(row, column, default=None):
    """
    Safely get a value from a pandas Series row.

    Handles missing columns, None values, and NaN gracefully.

    Parameters
    ----------
    row : pandas.Series
        Row from a DataFrame.
    column : str
        Column name to look up.
    default : optional
        Default value if column is missing or value is None/NaN.

    Returns
    -----__
        The value from the row, or default.
    """
    try:
        value = row[column]
        if value is None:
            return default
        if isinstance(value, float) and np.isnan(value):
            return default
        if isinstance(value, (int, float)):
            return value
        return value
    except KeyError:
        return default


def _normalize_rainfall(rainfall_mm):
    """
    Normalize rainfall component to 0-1 range.

    Uses threshold-based normalization:
    - Below MIN_RAINFALL_MM: score 0 (low risk)
    - Between thresholds: linear interpolation
    - Above RAINFALL_HIGH_THRESHOLD: score 1 (max risk)

    Parameters
    ----------
    rainfall_mm : float
        Rainfall in millimeters over 24 hours.

    Returns
    -------
    float
        Normalized score in [0, 1] range.
    """
    if not isinstance(rainfall_mm, (int, float)):
        return 0.0

    if rainfall_mm <= MIN_RAINFALL_MM:
        return 0.0

    if rainfall_mm >= RAINFALL_HIGH_THRESHOLD:
        return 1.0

    if rainfall_mm <= RAINFALL_MODERATE_THRESHOLD:
        range_ = RAINFALL_MODERATE_THRESHOLD - MIN_RAINFALL_MM
        if range_ > 0:
            ratio = (rainfall_mm - MIN_RAINFALL_MM) / range_
        else:
            ratio = 0.0
        return min(max(ratio, 0.0), 1.0)
    else:
        range_ = RAINFALL_HIGH_THRESHOLD - RAINFALL_MODERATE_THRESHOLD
        if range_ > 0:
            ratio = (rainfall_mm - RAINFALL_MODERATE_THRESHOLD) / range_
        else:
            ratio = 1.0
        return min(max(ratio, 0.0), 1.0)


def _normalize_river_level(river_m):
    """
    Normalize river level component to 0-1 range.

    Uses threshold-based normalization similar to rainfall.

    Parameters
    ----------
    river_m : float
        River level in meters.

    Returns
    -------
    float
        Normalized score in [0, 1] range.
    """
    if not isinstance(river_m, (int, float)):
        return 0.0

    if river_m <= RIVER_MODERATE_THRESHOLD:
        if RIVER_MODERATE_THRESHOLD > 0:
            ratio = river_m / RIVER_MODERATE_THRESHOLD
        else:
            ratio = 0.0
        return min(max(ratio, 0.0), 0.5)  # Cap at 0.5 for "moderate"

    if river_m >= RIVER_HIGH_THRESHOLD:
        return 1.0  # Max risk

    if RIVER_HIGH_THRESHOLD > RIVER_MODERATE_THRESHOLD:
        ratio = (river_m - RIVER_MODERATE_THRESHOLD) / (RIVER_HIGH_THRESHOLD - RIVER_MODERATE_THRESHOLD)
    else:
        ratio = 0.5
    return min(max(ratio, 0.5), 1.0)  # Scale from 0.5 to 1.0


def _normalize_saturation(saturation_pct):
    """
    Normalize soil saturation percentage to 0-1 range.

    Parameters
    ----------
    saturation_pct : float
        Soil saturation percentage (0-100).

    Returns
    -------
    float
        Normalized score in [0, 1] range.
    """
    if not isinstance(saturation_pct, (int, float)):
        return 0.0

    if saturation_pct <= 0:
        return 0.0

    if saturation_pct >= SATURATION_HIGH_THRESHOLD:
        return 1.0

    if saturation_pct >= SATURATION_MODERATE_THRESHOLD:
        range_ = SATURATION_HIGH_THRESHOLD - SATURATION_MODERATE_THRESHOLD
        if range_ > 0:
            ratio = (saturation_pct - SATURATION_MODERATE_THRESHOLD) / range_
        else:
            ratio = 1.0
        return min(max(ratio, 0.0), 1.0)
    else:
        if SATURATION_MODERATE_THRESHOLD > 0:
            ratio = saturation_pct / SATURATION_MODERATE_THRESHOLD
        else:
            ratio = 0.0
        return min(max(ratio, 0.0), 0.5)  # Cap at 0.5 for "moderate"


def _normalize_population(population_exposed):
    """
    Normalize population exposed component to 0-1 range.

    Larger populations contribute more to risk, but with diminishing returns.

    Parameters
    ----------
    population_exposed : int
        Number of people exposed to flood risk.

    Returns
    -------
    float
        Normalized score in [0, 1] range.
    """
    if not isinstance(population_exposed, (int, float)):
        return 0.0

    if population_exposed < MIN_POPULATION_THRESHOLD:
        if MIN_POPULATION_THRESHOLD > 0:
            ratio = population_exposed / MIN_POPULATION_THRESHOLD
        else:
            ratio = 0.0
        return min(max(ratio, 0.0), 0.3)  # Cap at 0.3 for very small populations

    if population_exposed < MIN_POPULATION_THRESHOLD * 10:
        scaled = population_exposed / MIN_POPULATION_THRESHOLD
        return min(max(scaled, 0.3), 0.7)  # Scale from 0.3 to 0.7

    large_scale = min(population_exposed / (MIN_POPULATION_THRESHOLD * 50), 1.0)
    return min(large_scale, 0.9)