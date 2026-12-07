"""Base class for data sources (kept separate so connectors can import it without cycles)."""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class DataIngestor(ABC):
    """Abstract base class for data ingestion from various sources."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.logger = logging.getLogger(__name__)

    @abstractmethod
    async def fetch_data(self, *args, **kwargs) -> List[Dict[str, Any]]:
        """Fetch data from the source."""
        pass

    @abstractmethod
    def normalize_data(self, raw_data: Any) -> List[Dict[str, Any]]:
        """Normalize data into a standard format."""
        pass

    async def process(self) -> List[Dict[str, Any]]:
        """Fetch and normalize data."""
        try:
            raw_data = await self.fetch_data()
            normalized_data = self.normalize_data(raw_data)
            return normalized_data
        except Exception as e:
            self.logger.error(f"Error in data ingestion: {str(e)}", exc_info=True)
            raise
