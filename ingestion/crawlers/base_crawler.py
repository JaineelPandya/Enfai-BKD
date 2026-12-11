"""
app/ingestion/crawlers/base_crawler.py

Abstract base class for all metadata crawlers.
"""
from abc import ABC, abstractmethod


class BaseCrawler(ABC):
    """
    Abstract base class defining the standard interface for all metadata crawlers.
    All crawlers must implement this so ingestion services are decoupled from the 
    specific crawler implementation.
    """

    @abstractmethod
    def fetch_metadata(self, from_date: str, to_date: str) -> list[dict]:
        """
        Fetch circular metadata for the given date range.

        Parameters
        ----------
        from_date : str
            Start date (e.g. DD-MM-YYYY or YYYY-MM-DD).
        to_date : str
            End date (e.g. DD-MM-YYYY or YYYY-MM-DD).

        Returns
        -------
        list[dict]
            A list of canonical metadata records representing the circulars.
        """
        pass
