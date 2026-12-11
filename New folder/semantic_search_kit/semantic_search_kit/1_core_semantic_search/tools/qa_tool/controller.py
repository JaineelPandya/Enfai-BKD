"""
Q&A Tool for document question answering using RAG.
"""
from mcp_server.tool_interfaces import BaseTool
from utils.logging import setup_logging
from .workflow import QAWorkflow

logger = setup_logging("qa_tool")


class QATool(BaseTool):
    """
    Answers specific questions from documents using RAG (Retrieval-Augmented Generation).
    Combines vector search (Qdrant) + keyword search (BM25) for hybrid retrieval.
    """
    
    name = "question_and_answer"
    description = "Answer specific questions from documents using RAG"

    def __init__(self):
        self.workflow = QAWorkflow()

    def execute(self, query: str, file_path: str = None, **kwargs) -> dict:
        """
        Execute Q&A on a document or knowledge base.

        Args:
            query: Question to answer (e.g., "What is the agenda?")
            file_path: Absolute path to document (PDF/DOCX/TXT), or None to search KB
            **kwargs: Additional options (selected_doc_ids, original_filename, session_id, etc.)
        
        Returns:
            Result dict with answer or error
        """
        if not self.validate_inputs(query, file_path):
            return {
                "success": False,
                "error": "Invalid inputs: check file path and query"
            }
        
        logger.info(f"Q&A query: '{query}' on {file_path if file_path else 'knowledge base'}")
        return self.workflow.execute(
            query=query,
            file_path=file_path,
            selected_doc_ids=kwargs.get('selected_doc_ids'),
            original_filename=kwargs.get('original_filename'),
            session_id=kwargs.get('session_id'),  # Pass session_id for temp collection search
            chat_history=kwargs.get('chat_history')  # Conversation memory for follow-up questions
        )

    def validate_inputs(self, query: str, file_path: str = None) -> bool:
        """Validate inputs."""
        import os
        
        if not query or len(query.strip()) < 3:
            logger.warning("Query too short")
            return False
        
        # If file_path is None, we're querying the knowledge base (valid!)
        if file_path is None:
            return True
            
        # If file_path is provided, validate it exists
        if not os.path.exists(file_path):
            logger.warning(f"File not found: {file_path}")
            return False

        # Support PDF, DOCX, TXT
        if not file_path.lower().endswith(('.pdf', '.docx', '.doc', '.txt')):
            logger.warning(f"Invalid file type: {file_path}")
            return False
            
        return True
