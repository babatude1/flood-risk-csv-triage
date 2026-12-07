# Ward/District Flood-Risk CSV Triage

## What was done
Built a triage tool that ranks wards/districts by flood-risk signals from CSV inputs while warning about missing or stale data.

## Why was it done
To support the real decision: "Which areas should be reviewed first, and where is the data too weak to trust?" Shows geospatial-adjacent decision support without pretending to be a full GIS platform.

## What was achieved
- Reads CSV with flood-risk fields: rainfall, river level, soil saturation, population exposed, last_updated
- Computes weighted risk score (rainfall 30%, river 25%, saturation 20%, population 15%)
- Data quality checks: missing fields, stale data (>24h), impossible values, negative values
- Confidence assessment: high/medium/low based on data quality and staleness
- Ranked output with risk score and confidence per ward
- Summary statistics: total wards, high/medium/low risk counts, confidence distribution
- 25+ test cases covering basic functionality, edge cases, quality flags, and export formats

**Key files**: src/flood_triage/core.py, src/flood_triage/scoring.py, src/flood_triage/quality_checks.py
