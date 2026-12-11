"""
app/services/search/knowledge_graph_service.py
Knowledge graph service for regulatory relationships and entity linking.

Features:
1. Entity extraction and linking
2. Relationship mapping (amendments, superseded, related)
3. Graph traversal for related documents
4. Regulatory framework visualization
5. Entity disambiguation
"""

import logging
import re
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple, Any
from collections import defaultdict

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class KnowledgeGraphService:
    """Service for building and querying a knowledge graph of regulatory relationships."""
    
    def __init__(self):
        # In-memory graph storage
        self._nodes: Dict[str, Dict] = {}  # entity_id -> entity_data
        self._edges: Dict[str, List[Dict]] = defaultdict(list)  # source_id -> [edges]
        
        # Entity types
        self._entity_types = {
            "circular": "Circular",
            "regulation": "Regulation",
            "department": "Department",
            "entity": "Entity",
            "violation": "Violation",
            "penalty": "Penalty",
            "date": "Date",
            "person": "Person",
        }
        
        # Relationship types
        self._relationship_types = {
            "AMENDS": "Amends",
            "SUPERSEDED_BY": "Superseded by",
            "RELATED_TO": "Related to",
            "ISSUED_BY": "Issued by",
            "APPLIES_TO": "Applies to",
            "VIOLATES": "Violates",
            "RESULTS_IN": "Results in",
            "CITATIONS": "Cites",
        }
        
        # Pre-built entity patterns
        self._circular_patterns = self._build_circular_patterns()
        self._department_patterns = self._build_department_patterns()
        
        # Load initial graph data
        self._load_initial_data()
    
    def _build_circular_patterns(self) -> List[re.Pattern]:
        """Build regex patterns for circular number extraction."""
        patterns = [
            # SEBI circulars
            re.compile(r"SEBI/HO/[A-Z]+/[A-Z]+/\d+/\d+", re.IGNORECASE),
            re.compile(r"CIR/[A-Z]+/\d+/\d+", re.IGNORECASE),
            # NSE circulars
            re.compile(r"NSE/CML/\d+", re.IGNORECASE),
            re.compile(r"NCL/[A-Z]+/\d+", re.IGNORECASE),
            # SAT appeals
            re.compile(r"AL/\d+/\d+", re.IGNORECASE),
            re.compile(r"APPEAL/\d+/\d+", re.IGNORECASE),
        ]
        return patterns
    
    def _build_department_patterns(self) -> Dict[str, re.Pattern]:
        """Build regex patterns for department extraction."""
        departments = {
            "MRDD": re.compile(r"MRDD|MARKET\s+REGULATION", re.IGNORECASE),
            "CFD": re.compile(r"CFD|CORPORATE\s+FINANCE", re.IGNORECASE),
            "IMDD": re.compile(r"IMDD|INSPECTIONS", re.IGNORECASE),
            "EFD": re.compile(r"EFD|ENFORCEMENT|FRAUD", re.IGNORECASE),
        }
        return departments
    
    def _load_initial_data(self):
        """Load initial graph data from existing documents."""
        try:
            # This would load from a knowledge graph database
            # For now, we use in-memory storage
            logger.info("[KnowledgeGraph] Knowledge graph initialized with in-memory storage")
        except Exception as e:
            logger.error(f"[KnowledgeGraph] Failed to load initial data: {e}")
    
    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities from text."""
        entities = []
        
        # Extract circular numbers
        for pattern in self._circular_patterns:
            matches = pattern.findall(text)
            for match in matches:
                entity_id = f"circular:{match.upper()}"
                if entity_id not in self._nodes:
                    self._nodes[entity_id] = {
                        "id": entity_id,
                        "type": "circular",
                        "value": match.upper(),
                        "text": match,
                    }
                entities.append({
                    "id": entity_id,
                    "type": "circular",
                    "value": match.upper(),
                    "text": match,
                    "confidence": 0.95,
                })
        
        # Extract departments
        for dept, pattern in self._department_patterns.items():
            matches = pattern.findall(text)
            for match in matches:
                entity_id = f"department:{dept}"
                if entity_id not in self._nodes:
                    self._nodes[entity_id] = {
                        "id": entity_id,
                        "type": "department",
                        "value": dept,
                        "text": match,
                    }
                entities.append({
                    "id": entity_id,
                    "type": "department",
                    "value": dept,
                    "text": match,
                    "confidence": 0.90,
                })
        
        # Extract dates
        date_patterns = [
            re.compile(r"\d{4}-\d{2}-\d{2}"),
            re.compile(r"\d{2}-\d{2}-\d{4}"),
            re.compile(r"\d{8}"),
        ]
        for pattern in date_patterns:
            matches = pattern.findall(text)
            for match in matches:
                entity_id = f"date:{match}"
                if entity_id not in self._nodes:
                    self._nodes[entity_id] = {
                        "id": entity_id,
                        "type": "date",
                        "value": match,
                        "text": match,
                    }
                entities.append({
                    "id": entity_id,
                    "type": "date",
                    "value": match,
                    "text": match,
                    "confidence": 0.85,
                })
        
        return entities
    
    def extract_relationships(self, circular1: str, circular2: str, 
                             context: str) -> List[str]:
        """Extract relationships between two circulars."""
        relationships = []
        context_lower = context.lower()
        
        # Check for amendment relationship
        amendment_keywords = ["amend", "amendment", "modify", "modification"]
        for keyword in amendment_keywords:
            if keyword in context_lower:
                # Check which one is newer
                if self._is_newer(circular1, circular2):
                    relationships.append("AMENDS")
                else:
                    relationships.append("SUPERSEDED_BY")
                break
        
        # Check for related relationship
        related_keywords = ["refer", "reference", "see also", "further to"]
        for keyword in related_keywords:
            if keyword in context_lower:
                relationships.append("RELATED_TO")
                break
        
        return relationships
    
    def _is_newer(self, circular1: str, circular2: str) -> bool:
        """Determine if circular1 is newer than circular2."""
        # Extract year from circular number
        year1 = self._extract_year(circular1)
        year2 = self._extract_year(circular2)
        
        if year1 and year2:
            return year1 > year2
        
        # If years are same, compare full numbers
        return circular1 > circular2
    
    def _extract_year(self, circular: str) -> Optional[int]:
        """Extract year from circular number."""
        # Try to find 4-digit year
        match = re.search(r"\d{4}", circular)
        if match:
            year = int(match.group())
            if 2000 <= year <= 2100:
                return year
        return None
    
    def add_circular(self, circular_id: str, title: str, department: str,
                    published_date: str, content: str = "") -> bool:
        """Add a circular to the knowledge graph."""
        entity_id = f"circular:{circular_id.upper()}"
        
        self._nodes[entity_id] = {
            "id": entity_id,
            "type": "circular",
            "value": circular_id.upper(),
            "title": title,
            "department": department,
            "published_date": published_date,
            "content": content,
        }
        
        # Extract entities from content
        entities = self.extract_entities(content)
        
        # Create edges for department
        dept_id = f"department:{department.upper()}"
        if dept_id in self._nodes:
            self._add_edge(entity_id, dept_id, "ISSUED_BY")
        
        logger.info(f"[KnowledgeGraph] Added circular: {circular_id}")
        return True
    
    def add_relationship(self, source_id: str, target_id: str, 
                        relationship: str) -> bool:
        """Add a relationship between two entities."""
        edge_id = f"{source_id}:{relationship}:{target_id}"
        
        self._edges[source_id].append({
            "id": edge_id,
            "source": source_id,
            "target": target_id,
            "type": relationship,
        })
        
        logger.info(f"[KnowledgeGraph] Added relationship: {source_id} -> {relationship} -> {target_id}")
        return True
    
    def _add_edge(self, source_id: str, target_id: str, relationship: str) -> bool:
        """Add an edge to the graph."""
        return self.add_relationship(source_id, target_id, relationship)
    
    def get_related_circulars(self, circular_id: str, 
                             max_depth: int = 2) -> List[Dict[str, Any]]:
        """Get circulars related to a given circular."""
        related = []
        visited = set()
        queue = [(f"circular:{circular_id.upper()}", 0)]
        
        while queue:
            current_id, depth = queue.pop(0)
            
            if current_id in visited or depth > max_depth:
                continue
            
            visited.add(current_id)
            
            if current_id in self._nodes:
                node = self._nodes[current_id]
                if node["type"] == "circular":
                    related.append({
                        "circular_id": node["value"],
                        "title": node.get("title", ""),
                        "depth": depth,
                    })
            
            # Get edges from current node
            for edge in self._edges.get(current_id, []):
                if edge["type"] in ["AMENDS", "SUPERSEDED_BY", "RELATED_TO"]:
                    queue.append((edge["target"], depth + 1))
        
        return related
    
    def get_department_circulars(self, department: str) -> List[Dict[str, Any]]:
        """Get all circulars issued by a department."""
        dept_id = f"department:{department.upper()}"
        
        if dept_id not in self._nodes:
            return []
        
        circulars = []
        
        # Find all circulars that have ISSUED_BY edge to this department
        for source_id, edges in self._edges.items():
            for edge in edges:
                if edge["type"] == "ISSUED_BY" and edge["target"] == dept_id:
                    if source_id in self._nodes:
                        circulars.append(self._nodes[source_id])
        
        return circulars
    
    def get_regulatory_framework(self, topic: str) -> Dict[str, Any]:
        """Get regulatory framework for a topic."""
        framework = {
            "topic": topic,
            "circulars": [],
            "departments": [],
            "violations": [],
            "penalties": [],
        }
        
        # Search for topic-related entities
        topic_lower = topic.lower()
        
        for entity_id, node in self._nodes.items():
            if node["type"] == "circular":
                title = node.get("title", "").lower()
                content = node.get("content", "").lower()
                
                if topic_lower in title or topic_lower in content:
                    framework["circulars"].append({
                        "id": node["id"],
                        "value": node["value"],
                        "title": node.get("title", ""),
                    })
            
            elif node["type"] == "department":
                if topic_lower in node["value"].lower():
                    framework["departments"].append({
                        "id": node["id"],
                        "value": node["value"],
                    })
        
        return framework
    
    def get_entity_info(self, entity_id: str) -> Optional[Dict[str, Any]]:
        """Get information about an entity."""
        return self._nodes.get(entity_id)
    
    def get_entity_relationships(self, entity_id: str) -> List[Dict[str, Any]]:
        """Get all relationships for an entity."""
        relationships = []
        
        # Outgoing edges
        for edge in self._edges.get(entity_id, []):
            target = self._nodes.get(edge["target"], {})
            relationships.append({
                "source": edge["source"],
                "target": edge["target"],
                "target_value": target.get("value", ""),
                "type": edge["type"],
            })
        
        # Incoming edges
        for source_id, edges in self._edges.items():
            for edge in edges:
                if edge["target"] == entity_id:
                    source = self._nodes.get(source_id, {})
                    relationships.append({
                        "source": source_id,
                        "source_value": source.get("value", ""),
                        "target": edge["target"],
                        "type": edge["type"],
                    })
        
        return relationships
    
    def search(self, query: str, entity_type: str = None, 
              limit: int = 10) -> List[Dict[str, Any]]:
        """Search for entities by query."""
        results = []
        
        query_lower = query.lower()
        
        for entity_id, node in self._nodes.items():
            if entity_type and node["type"] != entity_type:
                continue
            
            # Check if query matches entity value or title
            value = node.get("value", "").lower()
            title = node.get("title", "").lower()
            
            if query_lower in value or query_lower in title:
                results.append({
                    "id": entity_id,
                    "type": node["type"],
                    "value": node.get("value", ""),
                    "title": node.get("title", ""),
                    "score": 1.0,
                })
        
        # Sort by score and limit
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]
    
    def get_graph_stats(self) -> Dict[str, Any]:
        """Get knowledge graph statistics."""
        return {
            "total_nodes": len(self._nodes),
            "total_edges": sum(len(edges) for edges in self._edges.values()),
            "entity_types": {
                entity_type: sum(1 for n in self._nodes.values() if n["type"] == entity_type)
                for entity_type in self._entity_types.values()
            },
            "relationship_types": {
                rel_type: sum(1 for edges in self._edges.values() 
                             for e in edges if e["type"] == rel_type)
                for rel_type in self._relationship_types.values()
            },
        }
    
    def clear(self):
        """Clear the knowledge graph."""
        self._nodes.clear()
        self._edges.clear()
        logger.info("[KnowledgeGraph] Knowledge graph cleared")