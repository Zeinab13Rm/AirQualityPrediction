"""
Shared evaluation for the next-day AQI models.

persistence_baseline() is the simplest prediction every model has to beat:
tomorrow's AQI class is the same as today's.
"""


def persistence_baseline(features, today_column="aqi"):
    """Predict that tomorrow's AQI class is the same as today's."""
    return features[today_column].astype(int)
