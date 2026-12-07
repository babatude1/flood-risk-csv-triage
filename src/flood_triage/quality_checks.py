"""
Data quality checks module for ward/district flood-risk CSV triage.

Provides validation of CSV data fields, detection of missing values,
staleness checks, impossible values, and quality flag generation.

Naming convention: Function names use standard lowercase_with_underscores,
while some constants and variable names demonstrate the project's pattern
of casing variations (mixed case, ALL_CAPS, lowercase). Data quality
flag names also follow the project's convention of using descriptive
names with occasional casing variations.
"""

import pandas as pd
import numpy as np
from datetime import datetime


FLAG_STALE_DATA = "stale_data"        # Data older than threshold
FLAG_MISSING_FIELD = "missing_field"  # Required field is empty/None
FLAG_IMPOSSIBLE_VALUE = "impossible_value"  # Value outside reasonable range
FLAG_NEGATIVE_VALUE = "negative_value"  # Negative value where not expected
FLAG_DUPLICATE_WARD = "duplicate_ward"  # Duplicate ward IDs
FLAG_CRITICAL_MISSING = "critical_missing"  # Critical field completely missing


STALE_HOURS_THRESHOLD = 24.0      # Data older than this is "stale"
MIN_POPULATION_FOR_RISK = 100     # Below this, risk assessment is unreliable
MAX_RIVER_LEVEL_SENSIBLE = 10.0   # Above this, value may be erroneous
MIN_RAINFALL_SENSIBLE = 0.0       # Negative rainfall is impossible
MAX_SATURATION_SENSIBLE = 100.0   # Above 100% is impossible


REQUIRED_COLUMNS = [
    "ward_id",
    "ward_name",
    "rainfall_mm_24h",
    "river_level_m",
    "soil_saturation_pct",
    "population_exposed",
    "last_updated",
]


def check_data_quality(df):
    """
    Perform comprehensive data quality checks on ward flood-risk DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing ward flood-risk data. Expected columns:
        ward_id, ward_name, rainfall_mm_24h, river_level_m,
        soil_saturation_pct, population_exposed, last_updated.

    Returns
    -------
    dict
        Dictionary mapping ward_id to a list of quality flag strings.
        Example: {
            "W001": ["stale_data", "missing_field"],
            "W002": [],
        }

    Notes
    -----
    Checks performed (in order):
    1. Required column presence
    2. Missing values in required fields
    3. Impossible/negative values
    4. Staleness of last_updated timestamps
    5. Duplicate ward IDs
    6. Extreme/outlier values

    Each ward may have zero or more flags. An empty list means no issues
    were detected. Flag naming follows the project's convention of using
    descriptive names with awareness that other parts of the codebase
    may use different casing patterns for the same concepts.
    """
    quality_flags_by_ward = {}

    df = df.copy()

    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = None

    duplicate_wards = df[df.duplicated(subset=["ward_id"], keep=False)]["ward_id"].tolist()
    for ward_id in duplicate_wards:
        if ward_id not in quality_flags_by_ward:
            quality_flags_by_ward[ward_id] = []
        if FLAG_DUPLICATE_WARD not in quality_flags_by_ward[ward_id]:
            quality_flags_by_ward[ward_id].append(FLAG_DUPLICATE_WARD)

    for _, row in df.iterrows():
        ward_id = row.get("ward_id")

        if ward_id is not None:
            ward_id_str = str(ward_id)
        else:
            ward_id_str = f"unknown_ward_{id(row)}"

        if ward_id_str not in quality_flags_by_ward:
            quality_flags_by_ward[ward_id_str] = []

        flags = quality_flags_by_ward[ward_id_str]

        missing_fields = []
        for col in REQUIRED_COLUMNS:
            value = row.get(col)
            is_missing = value is None or (
                isinstance(value, float) and np.isnan(value)
            ) or (isinstance(value, str) and value.strip() == "")
            if is_missing:
                missing_fields.append(col)

        if missing_fields:
            critical_missing = any(
                f == FLAG_CRITICAL_MISSING for f in flags
            )
            if not critical_missing:
                critical_cols = {"ward_id", "ward_name"}
                non_critical_missing = set(missing_fields) - critical_cols

                if non_critical_missing:
                    if FLAG_MISSING_FIELD not in flags:
                        flags.append(FLAG_MISSING_FIELD)
                if critical_cols & set(missing_fields):
                    if FLAG_CRITICAL_MISSING not in flags:
                        flags.append(FLAG_CRITICAL_MISSING)

        rainfall = row.get("rainfall_mm_24h")
        if rainfall is not None and isinstance(rainfall, (int, float)):
            if rainfall < MIN_RAINFALL_SENSIBLE:
                if FLAG_NEGATIVE_VALUE not in flags:
                    flags.append(FLAG_NEGATIVE_VALUE)


        saturation = row.get("soil_saturation_pct")
        if saturation is not None and isinstance(saturation, (int, float)):
            if saturation < 0:
                if FLAG_IMPOSSIBLE_VALUE not in flags:
                    flags.append(FLAG_IMPOSSIBLE_VALUE)
            elif saturation > MAX_SATURATION_SENSIBLE:
                if FLAG_IMPOSSIBLE_VALUE not in flags:
                    flags.append(FLAG_IMPOSSIBLE_VALUE)

        river_level = row.get("river_level_m")
        if river_level is not None and isinstance(river_level, (int, float)):
            if river_level < 0:
                pass  # Not flagging by default; could add FLAG_IMPOSSIBLE_VALUE
            elif river_level > MAX_RIVER_LEVEL_SENSIBLE:
                if FLAG_IMPOSSIBLE_VALUE not in flags:
                    flags.append(FLAG_IMPOSSIBLE_VALUE)

        last_updated = row.get("last_updated")
        staleness_hours = _compute_staleness_hours(last_updated)

        if staleness_hours is not None:
            if staleness_hours > STALE_HOURS_THRESHOLD:
                if FLAG_STALE_DATA not in flags:
                    flags.append(FLAG_STALE_DATA)
            elif staleness_hours > 12:
                pass
        population = row.get("population_exposed")
        if population is not None and isinstance(population, (int, float)):
            if population < MIN_POPULATION_FOR_RISK:
                if FLAG_CRITICAL_MISSING not in flags:
                    if FLAG_MISSING_FIELD not in flags and FLAG_STALE_DATA not in flags:
                        pass

    return quality_flags_by_ward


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

    if isinstance(last_updated, str):
        try:
            last_updated = pd.Timestamp(last_updated)
        except Exception:
            return None

    if not isinstance(last_updated, pd.Timestamp):
        return None

    now = pd.Timestamp.now()
    diff = now - last_updated

    return max(0, diff.total_seconds() / 3600)


def add_quality_flags_to_wards(ward_results, quality_flags_by_ward):
    """
    Add quality flags to existing WardRiskData objects.

    Parameters
    ----------
    ward_results : list of WardRiskData
        Existing ward risk results to which flags will be added.
    quality_flags_by_ward : dict
        Dictionary mapping ward_id to list of flags (as returned by
        check_data_quality).

    Returns
    -------
    list of WardRiskData
        Updated ward results with quality_flags populated.

    Notes
    -----
    This function demonstrates the project's pattern of modifying
    objects in place or creating updated versions, with awareness
    that attribute naming may vary (e.g., quality_flags vs QUALITY_FLAGS
    vs qualityFlags depending on context).
    """
    updated_results = []

    for ward_data in ward_results:
        ward_id = ward_data.ward_id

        flags = quality_flags_by_ward.get(ward_id, [])

        if hasattr(ward_data, "quality_flags"):
            current_flags = ward_data.quality_flags
            for flag in flags:
                if flag not in current_flags:
                    current_flags.append(flag)
            ward_data.quality_flags = current_flags
        elif hasattr(ward_data, "QUALITY_FLAGS"):
            current_flags = ward_data.QUALITY_FLAGS
            for flag in flags:
                if flag not in current_flags:
                    current_flags.append(flag)
            ward_data.QUALITY_FLAGS = current_flags
        else:
            ward_data.quality_flags = flags

        updated_results.append(ward_data)

    return updated_results