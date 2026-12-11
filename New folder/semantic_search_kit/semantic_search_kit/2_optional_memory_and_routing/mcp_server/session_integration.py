"""
Integration wrapper for adding session context to orchestrator.
This file patches the LocalOrchestrator to add session support.
"""

import asyncio
from typing import Dict, Any, List
import logging
from services.session.session_manager import get_session_manager

logger = logging.getLogger(__name__)


def add_session_support_to_orchestrator(orchestrator_class):
    """
    Decorator/wrapper to add session support to orchestrator execute method.
    """
    original_execute = orchestrator_class.execute
    
    async def execute_with_session(self, 
                                   query: str,
                                   files: List[str],
                                   selected_doc_ids: List[int] = None,
                                   original_filename: str = None,
                                   ppt_theme: str = None,
                                   session_id: str = None) -> Dict[str, Any]:
        """
        Enhanced execute method with session context support.
        """
        session_manager = get_session_manager()
        
        # Get conversation context
        session_context = ""
        original_query = query  # keep the clean, un-enhanced query for history storage
        if session_id:
            # Last 12 messages (6 turns), each capped at 1500 chars. The old value
            # was 3 messages / 600 chars, which is why general chat "forgot" things
            # after a single exchange.
            session_context = session_manager.get_context_string(
                session_id, max_messages=12, max_chars_per_message=1500
            )
            if session_context:
                logger.info(f"Session {session_id}: Retrieved context with {len(session_context)} chars")
                # Enhance query with context for better understanding.
                # The prior context is capped/truncated (see
                # get_context_string) and clearly fenced off from the
                # actual new instruction below, so tools/LLM calls that
                # just consume `query` as a prompt can reliably tell
                # "background only" apart from "what to do now" — this
                # is what was causing confused/off-topic follow-up
                # replies and broken code/email edits.
                # NOTE: history is no longer glued into `query`. It is passed to the
                # orchestrator as a separate `chat_history` argument so every tool
                # (general chat, Q&A, planner) can use it without the history
                # being mistaken for the instruction.
            
            # Store the ORIGINAL (un-enhanced) user message. Storing the
            # context-stuffed version here was the other half of the bug:
            # each new turn would replay a previous turn's query that
            # already had context nested inside it, so the context block
            # kept growing and re-nesting turn over turn.
            session_manager.add_message(session_id, "user", original_query)
        
        # ── Summary verification + "send anyway" confirmation ──────────
        # "verify this summary" runs the fact-checker agent; after the email guard
        # has asked "send anyway, or fix them first?", the reply "send anyway" /
        # "cancel" is answered here (it contains no address, so the email intent
        # below would never match it).
        try:
            from services.verification import service as verification
            from services.verification import store as verification_store
            from services.verification.config import load_verification_config
            from services.session.last_summary_store import get_last_summary
            from tools.email_tool.composer import format_chat_reply, is_send_email_request

            _vcfg = load_verification_config()
            pending = (verification_store.get_pending(session_id, _vcfg.pending_ttl_seconds)
                       if session_id else None)
            v_reply, v_ok, v_tools = None, True, []
            if pending and verification.is_confirm_send(original_query):
                verification_store.clear_pending(session_id)
                current = get_last_summary(session_id)
                if not current or verification_store.summary_hash(current.summary_text) != pending.digest:
                    v_reply = ("The summary changed since I asked, so I haven't sent anything. "
                               "Ask me to mail it again and I'll re-check it.")
                else:
                    from tools.email_tool.controller import EmailTool
                    email_result = await asyncio.to_thread(
                        EmailTool().execute, query=pending.query, session_id=session_id, force=True)
                    v_reply = format_chat_reply(email_result)
                    v_ok = bool(email_result.get("success"))
                    v_tools = ["send_email"]
            elif pending and verification.is_cancel_send(original_query):
                verification_store.clear_pending(session_id)
                v_reply = "Okay, I haven't sent it. Say \"verify this summary\" to see what needs fixing."
            elif (_vcfg.enabled and verification.is_verify_request(original_query)
                  and not is_send_email_request(original_query)):
                from tools.verification_tool.controller import VerificationTool
                vres = await asyncio.to_thread(
                    VerificationTool().execute, query=original_query, session_id=session_id)
                v_reply = vres.get("result") if vres.get("success") else vres.get("error")
                v_ok = bool(vres.get("success")) or vres.get("code") == "no_summary"
                v_tools = ["verify_summary"]
            if v_reply is not None:
                if session_id and v_ok:
                    session_manager.add_message(session_id, "assistant", v_reply)
                out = {"success": v_ok, "result": v_reply, "files_processed": 0,
                       "tools_used": v_tools, "sources": []}
                if not v_ok:
                    out["error"] = v_reply
                return out
        except Exception as e:
            logger.error(f"Verification request handling failed: {e}", exc_info=True)
            return {"success": False, "error": f"Verification request failed: {e}"}

        # ── Email intent ───────────────────────────────────────────────
        # "make a pdf of the summary and mail it to xyz@gmail.com" is handled
        # here, before normal routing, so it can never be mistaken for a
        # "write me an email" request (General Chat) or re-run the summarizer.
        try:
            from tools.email_tool.composer import is_send_email_request, format_chat_reply
            if is_send_email_request(original_query):
                from tools.email_tool.controller import EmailTool
                # to_thread: the verification guard may run the (CPU-heavy) fact-checker first
                email_result = await asyncio.to_thread(
                    EmailTool().execute, query=original_query, session_id=session_id)
                reply = format_chat_reply(email_result)
                # "No summary yet" is guidance for the user, not a system failure.
                ok = bool(email_result.get("success")) or email_result.get("code") in (
                    "no_summary", "needs_confirmation")
                if session_id and ok:
                    session_manager.add_message(session_id, "assistant", reply)
                out = {
                    "success": ok,
                    "result": reply,
                    "files_processed": 0,
                    "tools_used": ["send_email"],
                    "sources": [],
                }
                if not ok:
                    out["error"] = reply
                return out
        except Exception as e:
            logger.error(f"Email request handling failed: {e}", exc_info=True)
            return {"success": False, "error": f"Email request failed: {e}"}

        # Call original execute
        # BUG FIX (root cause of "forgets the document / forgets the chat"):
        # session_id used to be dropped here, so the orchestrator always ran with
        # session_id=None -> no conversation context, no remembered file / doc_id,
        # and every follow-up looked like a brand-new chat.
        result = await original_execute(
            self,
            query=query,
            files=files,
            selected_doc_ids=selected_doc_ids,
            original_filename=original_filename,
            ppt_theme=ppt_theme,
            session_id=session_id,
            chat_history=session_context
        )
        
        # Store assistant response
        if session_id and result.get("success"):
            response = result.get("result", result.get("summary", ""))
            session_manager.add_message(session_id, "assistant", response)
        
        return result
    
    # Replace execute method
    orchestrator_class.execute = execute_with_session
    return orchestrator_class


#  Alternative: Patch at runtime
def patch_orchestrator_with_session():
    """
    Runtime patching of orchestrator to add session support.
    Call this at app startup.
    """
    from mcp_server.orchestrator import LocalOrchestrator
    add_session_support_to_orchestrator(LocalOrchestrator)
    logger.info("Orchestrator patched with session support")
