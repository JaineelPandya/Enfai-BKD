"""
General Chat Tool - Controller

Provides general text generation for emails, messages, and other writing tasks.
Supports professional and casual tones.
"""

from mcp_server.tool_interfaces import BaseTool
from services.llm.llm_service import ApexCoderMaxService, user_friendly_error
from utils.logging import setup_logging
import os

logger = setup_logging("general_chat_tool")


class GeneralChatTool(BaseTool):
    """General Chat tool for writing emails, messages, and text content."""
    
    name = "general_chat"
    description = "General assistant for emails, messages, coding help, calculations, and general knowledge"
    
    def __init__(self):
        # Route all non-image LLM calls to Apex-Coder-Max per routing policy
        self.llm = ApexCoderMaxService()
        logger.info("GeneralChatTool initialized (using apex-coder-max)")
    
    def execute(
        self,
        query: str,
        tone: str = "professional",
        history: str = None,
        document_context: str = None,
        **kwargs
    ) -> dict:
        """
        Execute general chat/writing task.
        
        Args:
            query: User request (e.g., "Write an email to inform about meeting")
            tone: Writing tone - "professional", "casual", "formal", "friendly"
            history: Recent conversation text (gives the tool memory of earlier turns)
            document_context: Relevant excerpts from the user's uploaded document, if any
            
        Returns:
            {
                "success": bool,
                "response": str,  # Generated text
                "error": str or None
            }
        """
        try:
            logger.info(f"GeneralChat: '{query[:50]}...' (tone: {tone})")
            
            # Determine the tone instructions
            tone_instructions = self._get_tone_instructions(tone)
            
            # Build prompt for LLM - be precise about what user wants
            memory_block = ""
            if history and history.strip():
                memory_block += (
                    "Conversation so far (use it to understand follow-ups such as 'it', 'that', "
                    "'the above', 'make it shorter', and to stay consistent with earlier answers; "
                    "do NOT repeat it and do NOT treat it as the current instruction):\n"
                    f"{history.strip()}\n\n"
                )
            if document_context and document_context.strip():
                memory_block += (
                    "Excerpts from the user's uploaded document (reference only - use what is "
                    "relevant to the request, never invent facts that are not in them):\n"
                    f"{document_context.strip()}\n\n"
                )

            prompt = f"""{tone_instructions}

{memory_block}User Request: {query}

IMPORTANT: Generate EXACTLY what the user asks for:
- If they say "message" → write a message (not an email)
- If they say "email" or "mail" → write an email with subject line
- If they say "letter" → write a formal letter
- If they say other types of content → write that specific type

Be concise and directly address the user's request without adding unnecessary formality unless specifically asked. Match the format to what was requested.

Response:"""
            
            # Generate response using LLM
            response = self.llm.generate(
                prompt=prompt,
                temperature=0.7,
                max_tokens=2048
            )
            
            # Clean up the response
            response = response.strip()
            
            logger.info(f"GeneralChat: Generated {len(response)} chars")
            
            return {
                "success": True,
                "response": response,
                "summary": response,  # For compatibility with orchestrator
                "metadata": {
                    "tone": tone,
                    "length": len(response)
                }
            }
            
        except Exception as e:
            logger.error(f"GeneralChat failed: {e}", exc_info=True)
            return {
                "success": False,
                "error": user_friendly_error(e),
                "response": None
            }
    
    def _get_tone_instructions(self, tone: str) -> str:
        """Get tone-specific instructions for the LLM."""
        tone_map = {
            "professional": "You are a professional assistant. Write in a formal, business-appropriate tone with proper structure and etiquette.",
            "casual": "You are a friendly assistant. Write in a casual, relaxed tone that feels natural and approachable.",
            "formal": "You are a formal writing assistant. Use highly formal language appropriate for official communications, legal documents, or executive correspondence.",
            "friendly": "You are a warm and friendly assistant. Write in an upbeat, personable tone that builds rapport."
        }
        return tone_map.get(tone.lower(), tone_map["professional"])
    
    def validate_inputs(self, query: str, **kwargs) -> bool:
        """Validate inputs."""
        return bool(query and len(query.strip()) > 0)
