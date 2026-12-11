from dataclasses import dataclass
from datetime import datetime
from typing import Optional


from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, List


@dataclass
class Circular:
    source_name: str
    title: str
    document_url: str
    file_type: str
    published_date: Optional[datetime]
    content: str
    # Relationship fields for tracking circular relationships
    amended_by_circular_no: Optional[str] = None  # Circular that amended this one
    modifies_circular_no: Optional[str] = None    # Circular that this one modifies/amends
    supersedes_circular_no: Optional[str] = None  # Circular that this one supersedes
    references_circular_nos: Optional[List[str]] = None  # List of circulars referenced in this one
