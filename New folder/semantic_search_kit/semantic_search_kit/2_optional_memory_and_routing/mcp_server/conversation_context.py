"""
Conversation Context Tracker for MCP Orchestrator

Maintains session state across messages to enable context-aware routing
and proper handling of follow-up questions.
"""

import os
import shutil
import tempfile
from typing import Dict, Optional, List
from dataclasses import dataclass, field
from datetime import datetime
from utils.logging import setup_logging

logger = setup_logging("conversation_context")

# Must match SESSION_UPLOADS_DIR in api/app.py — this is where uploaded
# files now persist across requests within a session (see app.py's /query
# handler for the bug this fixed: files used to get deleted at the end of
# every single request, breaking follow-ups like "generate ppt" right
# after "summarize this document").
SESSION_UPLOADS_DIR = os.getenv("SESSION_UPLOADS_DIR") or os.path.join(tempfile.gettempdir(), "nse_session_uploads")


@dataclass
class ConversationContext:
    """
    Tracks conversation state for a single session.
    
    Maintains history of tools used, files processed, and queries
    to enable intelligent follow-up question handling.
    """
    
    session_id: str
    last_tool_used: Optional[str] = None
    last_file_path: Optional[str] = None
    last_doc_id: Optional[int] = None
    last_filename: Optional[str] = None   # ORIGINAL upload name (registry key) — survives follow-up turns
    last_query: Optional[str] = None
    message_count: int = 0
    uploaded_files: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    last_updated: datetime = field(default_factory=datetime.now)
    
    def update(
        self, 
        tool: Optional[str] = None,
        file_path: Optional[str] = None,
        doc_id: Optional[int] = None,
        query: Optional[str] = None,
        filename: Optional[str] = None
    ):
        """
        Update context after tool execution.
        
        Args:
            tool: Name of tool that was executed
            file_path: Path to file that was processed
            doc_id: Document ID from database
            query: User's query
        """
        if tool:
            self.last_tool_used = tool
            logger.debug(f"[{self.session_id}] Tool used: {tool}")
        
        if file_path:
            self.last_file_path = file_path
            if file_path not in self.uploaded_files:
                self.uploaded_files.append(file_path)
            logger.debug(f"[{self.session_id}] File: {file_path}")
        
        if filename:
            self.last_filename = filename

        if doc_id is not None:
            self.last_doc_id = doc_id
            logger.debug(f"[{self.session_id}] Doc ID: {doc_id}")
        
        if query:
            self.last_query = query
            self.message_count += 1
            logger.debug(f"[{self.session_id}] Query #{self.message_count}: {query[:50]}...")
        
        self.last_updated = datetime.now()
    
    def to_dict(self) -> Dict:
        """Convert context to dictionary for passing to intent classifier."""
        return {
            "session_id": self.session_id,
            "last_tool_used": self.last_tool_used,
            "last_file_path": self.last_file_path,
            "last_doc_id": self.last_doc_id,
            "last_filename": self.last_filename,
            "last_query": self.last_query,
            "message_count": self.message_count,
            "uploaded_files": self.uploaded_files
        }
    
    def is_fresh_session(self) -> bool:
        """Check if this is a brand new session with no history."""
        return self.message_count == 0
    
    def has_context(self) -> bool:
        """Check if session has any useful context."""
        return (
            self.last_tool_used is not None or
            self.last_file_path is not None or
            self.last_doc_id is not None
        )


class ContextManager:
    """
    Global manager for all conversation contexts.
    
    Maintains a registry of active sessions and provides
    cleanup for inactive sessions.
    """
    
    def __init__(self, max_inactive_minutes: int = 60):
        """
        Initialize context manager.
        
        Args:
            max_inactive_minutes: Maximum minutes of inactivity before cleanup
        """
        self.contexts: Dict[str, ConversationContext] = {}
        self.max_inactive_minutes = max_inactive_minutes
        logger.info(f"✅ Context Manager initialized (TTL: {max_inactive_minutes}min)")
    
    def get_context(self, session_id: str) -> ConversationContext:
        """
        Get or create context for session.
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            ConversationContext instance
        """
        if session_id not in self.contexts:
            self.contexts[session_id] = ConversationContext(session_id=session_id)
            logger.info(f"📝 Created new context for session: {session_id}")
        
        return self.contexts[session_id]
    
    def _cleanup_session_uploads(self, session_id: str):
        """Delete the persisted upload directory for a session, if any."""
        session_dir = os.path.join(SESSION_UPLOADS_DIR, session_id)
        if os.path.isdir(session_dir):
            try:
                shutil.rmtree(session_dir)
                logger.info(f"🧹 Removed persisted uploads for session: {session_id}")
            except Exception as e:
                logger.warning(f"Failed to remove upload dir for session {session_id}: {e}")

    def cleanup_inactive(self):
        """Remove contexts for inactive sessions."""
        now = datetime.now()
        inactive_sessions = []
        
        for session_id, context in self.contexts.items():
            minutes_inactive = (now - context.last_updated).total_seconds() / 60
            if minutes_inactive > self.max_inactive_minutes:
                inactive_sessions.append(session_id)
        
        for session_id in inactive_sessions:
            del self.contexts[session_id]
            self._cleanup_session_uploads(session_id)
            logger.info(f"🧹 Cleaned up inactive session: {session_id}")
        
        if inactive_sessions:
            logger.info(f"Removed {len(inactive_sessions)} inactive session(s)")
    
    def get_active_count(self) -> int:
        """Get number of active sessions."""
        return len(self.contexts)
    
    def clear_session(self, session_id: str):
        """Clear a specific session context."""
        if session_id in self.contexts:
            del self.contexts[session_id]
            self._cleanup_session_uploads(session_id)
            logger.info(f"🗑️ Cleared session: {session_id}")


# Global singleton instance
_manager_instance: Optional[ContextManager] = None


def get_context_manager() -> ContextManager:
    """Get singleton context manager instance."""
    global _manager_instance
    if _manager_instance is None:
        _manager_instance = ContextManager()
    return _manager_instance


def get_context(session_id: str) -> ConversationContext:
    """
    Convenience function to get conversation context.
    
    Args:
        session_id: Session identifier
        
    Returns:
        ConversationContext for this session
    """
    if not session_id:
        # Return a temporary context if no session ID
        return ConversationContext(session_id="temp")
    
    manager = get_context_manager()
    return manager.get_context(session_id)


def clear_context(session_id: str):
    """
    Clear context for a session.
    
    Args:
        session_id: Session to clear
    """
    manager = get_context_manager()
    manager.clear_session(session_id)


def cleanup_inactive_sessions():
    """Clean up inactive sessions (can be called periodically)."""
    manager = get_context_manager()
    manager.cleanup_inactive()
