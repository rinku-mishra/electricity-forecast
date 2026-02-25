"""
electricity_forecast.data
==========================
Data-access layer for the ENTSO-E Transparency Platform API.

Exports
-------
EntsoeDataExplorer
    High-level client for fetching day-ahead prices and returning
    structured metadata, statistics, and optional raw data.

DataStructureInfo
    Immutable dataclass returned by every ``EntsoeDataExplorer`` fetch
    call, containing shape info, statistics, head/tail samples, and
    optionally the raw pandas object.
"""

from .entsoe_client import DataStructureInfo, EntsoeDataExplorer

__all__ = ["DataStructureInfo", "EntsoeDataExplorer"]
