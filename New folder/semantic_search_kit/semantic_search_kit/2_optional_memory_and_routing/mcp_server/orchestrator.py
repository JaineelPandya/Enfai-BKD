"""
LangGraph Orchestrator — Level 3: Multi-Step Planning + Self-Reflection
========================================================================
Drop-in replacement for the Strands Agent orchestrator.
ALL imports, signatures, and return shapes match your existing code EXACTLY.

What changes vs old orchestrator:
  ✅ NO more Strands Agent
  ✅ NO more intent_classifier keyword matching
  ✅ LLM plans steps automatically (multi-step support)
  ✅ LLM routes without keywords
  ✅ Self-reflection: auto-retry bad outputs
  ✅ Same execute() signature → api/app.py needs ZERO changes
  ✅ Same return dict shapes → frontend needs ZERO changes
  ✅ Keeps all: conversation_context, session_integration, ppt_theme, selected_doc_ids

Flow:
  execute() called
      ↓
  General Chat / No-file fast-paths (kept from old orchestrator)
      ↓
  plan_steps  → LLM creates ordered tool list
      ↓
  llm_decides → LLM picks tool for current step
      ↓
  run_tool    → ToolNode executes it
      ↓
  capture     → Saves output
      ↓
  reflect     → Quality check, retry if bad
      ↓
  advance     → Next step? YES → llm_decides | NO → END
"""

import os
import re
import json
import tempfile
import operator
from typing import TypedDict, List, Annotated, Literal, Optional, Dict, Any

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from pydantic import BaseModel, Field

from utils.logging import setup_logging
from mcp_server.conversation_context import get_context

logger = setup_logging("langgraph_orchestrator")


# ─────────────────────────────────────────────────────────────────
# 1. STATE
# ─────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages:              Annotated[list, operator.add]
    files:                 List[str]
    session_id:            str
    selected_doc_ids:      List[int]
    original_filename:     str
    ppt_theme:             str
    has_document:          bool   # a document is active in this conversation (uploaded now or earlier)
    doc_name:              str
    chat_history:          str    # recent conversation text (memory for follow-ups)
    plan:                  List[str]
    current_step:          int
    step_results:          List[dict]
    reflection_retries:    int
    reflection_verdict:    str
    final_result:          dict
    kpi_dashboard_markdown: str  # KPI tables extracted from summarization
    kpi_chart_path:         str  # KPI dashboard chart image path
    business_impact_data:   list  # Business Impact Map rows (reconciled against final report text)


# ─────────────────────────────────────────────────────────────────
# 2. PYDANTIC SCHEMAS
# ─────────────────────────────────────────────────────────────────

class ExecutionPlan(BaseModel):
    steps: List[str] = Field(
        description=(
            "Ordered list of tool names to execute. "
            "Allowed values: summarize_document, qa_document, generate_chart, "
            "generate_ppt, extract_tables, general_chat."
        )
    )
    reasoning: str = Field(description="Why you chose these steps in this order.")


class ReflectionResult(BaseModel):
    verdict: Literal["pass", "retry"] = Field(
        description="'pass' if output is complete and useful, 'retry' if not."
    )
    reason: str = Field(description="Brief reason.")
    improvement_hint: str = Field(
        default="",
        description="Specific improvement instruction if verdict is 'retry'."
    )


class ToolQuery(BaseModel):
    query: str = Field(
        description="The specific query or instruction to pass to the tool, derived from the user's request."
    )


# ─────────────────────────────────────────────────────────────────
# 3. TOOL WRAPPERS  (your existing controllers — untouched)
# ─────────────────────────────────────────────────────────────────

def make_tools(files, session_id, selected_doc_ids, original_filename, ppt_theme,
               chat_history="", runtime=None):
    """Wrap existing tool controllers with @tool so LangGraph can call them."""
    if runtime is None:
        runtime = {}   # tools write facts here (e.g. doc_id) for execute() to remember

    from tools.summarization_tool.controller import SummarizerTool
    from tools.chart_generation_tool.controller import ChartGenerationTool
    from tools.qa_tool.controller import QATool
    from tools.ppt_generation_tool.controller import PPTGenerationTool
    from tools.tabular_data_tool.controller import TabularDataTool
    from tools.general_chat_tool.controller import GeneralChatTool

    summarizer   = SummarizerTool()
    chart_ctrl   = ChartGenerationTool()
    qa_ctrl      = QATool()
    ppt_ctrl     = PPTGenerationTool()
    tabular_ctrl = TabularDataTool()
    chat_ctrl    = GeneralChatTool()

    # Same charts directory/base-URL convention used by api/app.py, so a
    # chart built here (via chart-from-last-table handoff) lands in the
    # same place and resolves to the same kind of URL as every other chart.
    charts_dir = os.getenv("CHARTS_DIR") or os.path.join(tempfile.gettempdir(), "charts")
    os.makedirs(charts_dir, exist_ok=True)
    api_base_url_env = os.getenv("API_BASE_URL", "")

    # KPI sentinel used to smuggle KPI markdown through the tool string return
    _KPI_SENTINEL = "\n<<<KPI_DASHBOARD_START>>>\n"
    _KPI_SENTINEL_END = "\n<<<KPI_DASHBOARD_END>>>"
    # Chart sentinel used to smuggle the KPI dashboard chart image path through
    # the same string-return channel (LangGraph tools return plain strings).
    _CHART_SENTINEL = "\n<<<KPI_CHART_START>>>\n"
    _CHART_SENTINEL_END = "\n<<<KPI_CHART_END>>>"
    # Business Impact Map sentinel — smuggles the reconciled impact rows
    # (list of {"entity","impact_type","reason"} dicts, JSON-encoded) back
    # out through the same string-return channel. Previously this field
    # was only ever set inside the tool's own result["metadata"], which
    # never survived the LangGraph tool-call boundary — so api/app.py's
    # fallback to orchestration metadata for the Business Impact Map graph
    # was silently always empty, for every summary mode.
    _BIZ_SENTINEL = "\n<<<BIZ_IMPACT_START>>>\n"
    _BIZ_SENTINEL_END = "\n<<<BIZ_IMPACT_END>>>"

    @tool
    def summarize_document(query: str) -> str:
        """
        Summarize or condense a document into a structured overview.
        Use for: summary, overview, brief, key points, recap, distil, crux, highlights, gist.
        """
        file_path = files[0] if files else None
        result = summarizer.execute(query=query, file_path=file_path, session_id=session_id)
        if result.get("success"):
            summary = result.get("summary", "No summary generated.")
            meta = result.get("metadata") or {}
            # Embed KPI markdown as sentinel so orchestrator can extract it
            kpi_md = meta.get("kpi_dashboard_markdown", "")
            if kpi_md and kpi_md.strip():
                summary = summary + _KPI_SENTINEL + kpi_md + _KPI_SENTINEL_END
            # Embed KPI dashboard chart path (risk/action/decision bar charts)
            chart_path = meta.get("kpi_chart_path")
            if chart_path:
                summary = summary + _CHART_SENTINEL + chart_path + _CHART_SENTINEL_END
            # Embed Business Impact Map rows, reconciled against the FINAL
            # report text (see workflow.py's per-mode reconciliation) —
            # this is what lets the graph/link stay current instead of
            # falling back to nothing or a stale pre-generation extraction.
            biz_data = meta.get("business_impact_data")
            if biz_data:
                try:
                    summary = summary + _BIZ_SENTINEL + json.dumps(biz_data) + _BIZ_SENTINEL_END
                except (TypeError, ValueError):
                    pass
            return summary
        return f"[ERROR] {result.get('error', 'Unknown error in summarizer')}"

    @tool
    def qa_document(query: str) -> str:
        """
        Answer specific questions from a document using RAG.
        Use for: what, when, who, where, why, how, explain, tell me about.
        """
        result = qa_ctrl.execute(
            query=query,
            file_path=files[0] if files else None,
            selected_doc_ids=selected_doc_ids,
            original_filename=original_filename,
            session_id=session_id,
            chat_history=chat_history
        )
        if result.get("success"):
            if result.get("doc_id") is not None:
                runtime["doc_id"] = result["doc_id"]   # remembered for later turns
            answer = result.get("answer", "No answer found.")
            if result.get("not_in_document"):
                # The document genuinely doesn't contain it - fall back to a general
                # answer (with conversation memory) instead of a dead end.
                general = chat_ctrl.execute(query=query, tone="professional", history=chat_history)
                if general.get("success") and general.get("response"):
                    return (
                        "I couldn't find this in the uploaded document, so here is a general answer:\n\n"
                        + general["response"]
                    )
            return answer
        return f"[ERROR] {result.get('error', 'Unknown error in QA tool')}"

    @tool
    def generate_chart(query: str) -> str:
        """
        Generate charts or graphs from CSV or Excel data files, OR from a
        table this session already extracted (e.g. "chart that data",
        "graph this", "turn that into a chart" following an extract_tables
        request) — no new file upload needed in that case.
        Use for: chart, graph, bar chart, pie chart, visualization, plot, trend line.
        """
        handoff_words = ("that data", "this data", "that table", "this table",
                          "from that", "from this", "chart that", "chart this",
                          "graph that", "graph this", "graph it", "chart it")
        wants_handoff = any(w in query.lower() for w in handoff_words)
        if (wants_handoff or not files) and session_id:
            handoff = tabular_ctrl.workflow.chart_from_last_table(
                session_id=session_id, charts_dir=charts_dir, api_base_url=api_base_url_env
            )
            if handoff:
                return (f"Chart generated at: {handoff['image_path']}\n"
                        f"{handoff['note']}")
        result = chart_ctrl.execute(query=query, file_path=files[0] if files else None)
        if result.get("success"):
            return f"Chart generated at: {result.get('image_path', 'unknown path')}"
        return f"[ERROR] {result.get('error', 'Unknown error in chart tool')}"

    @tool
    def generate_ppt(query: str) -> str:
        """
        Create a PowerPoint presentation from a document or from a previous summary.
        Use for: ppt, presentation, slides, deck, PowerPoint, slideshow.
        Also use as a SECOND step after summarize_document when both are needed.
        """
        result = ppt_ctrl.execute(
            query=query,
            file_path=files[0] if files else None,
            original_filename=original_filename,
            theme_name=ppt_theme,
            session_id=session_id
        )
        if result.get("success"):
            return f"PPT_PATH:{result.get('pptx_path', '')}|SUMMARY:{result.get('summary', 'Presentation generated.')}"
        return f"[ERROR] {result.get('error', 'Unknown error in PPT tool')}"

    @tool
    def extract_tables(query: str) -> str:
        """
        Extract tables from PDF/DOCX/XLSX and format as structured markdown tables.
        Use for: extract tables, tabular format, table data, rows and columns, tabular summary.
        """
        result = tabular_ctrl.execute(
            query=query,
            file_path=files[0] if files else None,
            session_id=session_id
        )
        if result.get("success"):
            return result.get("formatted_output", "Tables extracted.")
        return f"[ERROR] {result.get('error', 'Unknown error in tabular tool')}"

    @tool
    def general_chat(query: str) -> str:
        """
        Handle general queries: write emails, letters, do math, coding help, general knowledge.
        Use for: email writing, calculations, coding, greetings, definitions.
        """
        result = chat_ctrl.execute(query=query, tone="professional", history=chat_history)
        if result.get("success"):
            return result.get("response", "")
        return f"[ERROR] {result.get('error', 'Unknown error in chat tool')}"

    return [summarize_document, qa_document, generate_chart, generate_ppt, extract_tables, general_chat]


# ─────────────────────────────────────────────────────────────────
# 4. NODE BUILDERS
# ─────────────────────────────────────────────────────────────────

PLAN_PROMPT = """You are a precise document task router. Given a user query, output a JSON plan.

Available tools (pick the MOST relevant one or two):
  summarize_document  → use when: summarize, overview, brief, key points, crux, distil, recap
  qa_document         → use when: the question is clearly about the content of an uploaded/referenced document (find, tell me what the document says, explain this clause, according to the document)
  generate_chart      → use when: chart, graph, bar chart, pie chart, visualization, plot, diagram, trend
  generate_ppt        → use when: ppt, slides, presentation, deck, powerpoint
  extract_tables      → use when: extract tables, tabular format, rows and columns, spreadsheet
  general_chat        → use when: email, write, letter, coding, math, general knowledge, greetings, or ANY question not clearly tied to a specific uploaded document's content — including questions phrased as "what/who/how" if they are general knowledge (e.g. "what is AI", "write code for me", "how do I center a div") rather than about the document itself

Priority rules:
  - If query explicitly mentions chart/graph/plot → ALWAYS generate_chart
  - If query explicitly mentions ppt/presentation/slides → ALWAYS generate_ppt
  - If query mentions both summary AND ppt → steps: [summarize_document, generate_ppt]
  - If query asks a question specifically about an uploaded document's content → qa_document
  - If query is general knowledge, coding, writing, math, or otherwise not about a specific document → general_chat
  - If the message says a DOCUMENT IS LOADED for this conversation → treat any question about topics, risks, threats, numbers, people, plans, dates, reasons ("what/why/how/who/which/list/explain") as a question about THAT document → qa_document, even when the user does not say "document". Only use general_chat then for writing (email/letter), code, math, translation of given text, or greetings/thanks.
  - If NO document is loaded → general_chat for everything that is not a chart/ppt/table/summary request.
  - Default fallback (no document loaded) → general_chat (do NOT default to qa_document when nothing is loaded — it can only answer from a document)

Return ONLY valid JSON with keys 'steps' (array of tool names) and 'reasoning' (string)."""

TOOL_PROMPT = """You are a document assistant. Tools available:
summarize_document, qa_document, generate_chart, generate_ppt, extract_tables, general_chat.
Call the tool matching the current step. Use context from previous steps if available.
IMPORTANT: ALWAYS call a tool — never answer from memory or skip the tool call."""

REFLECT_PROMPT = """You are a quality reviewer. Evaluate the last tool output.
Return JSON with 'verdict' (pass or retry) and 'reason' (string) and 'improvement_hint' (string).

Rules:
  summarize_document: PASS if >100 words with real content. RETRY if vague/generic/<50 words.
  qa_document: PASS if it answers the question. RETRY only if completely empty.
  generate_chart / generate_ppt / extract_tables / general_chat: Always PASS.

Return ONLY valid JSON. No extra text."""


# Messages that are clearly NOT about a loaded document (writing, code, math, small talk)
_NON_DOC_RE = re.compile(
    r"""(
        \b(write|draft|compose)\b.{0,40}\b(e-?mail|mail|letter|message|note|post)\b |
        \b(write|generate|give\ me|create|make)\b.{0,25}\b(code|program|script|function|algorithm|query)\b |
        \d+\s*[\+\*/×÷]\s*\d+ |
        ^\s*(hi|hello|hey|thanks|thank\ you|good\ (morning|afternoon|evening))\b
    )""",
    re.I | re.X,
)


def _is_clearly_non_document(query: str) -> bool:
    return bool(_NON_DOC_RE.search(query or ""))


def _enforce_document_routing(steps: List[str], query: str, has_document: bool) -> List[str]:
    """
    Safety net for the planner LLM. When a document is active and the planner only chose
    general_chat for something that is not clearly writing/code/math/small-talk, send it to
    qa_document. This is what fixes "asked about the uploaded PDF, got a generic answer".
    """
    if not has_document:
        return steps
    if not steps or all(s == "general_chat" for s in steps):
        if not _is_clearly_non_document(query):
            logger.info("📌 Document active + planner chose general_chat → overriding to qa_document")
            return ["qa_document"]
    return steps


# Does the message refer to the document (used before pulling excerpts into writing tasks)?
_DOC_REF_RE = re.compile(
    r"\b(document|doc|pdf|file|report|summary|summaries|brief|minutes|mom|attached|above|"
    r"this|that|it|these|those|based on|from the)\b", re.I)


def make_plan_node(llm):
    planner = llm.with_structured_output(ExecutionPlan)

    def plan_steps(state: AgentState) -> dict:
        query = state["messages"][0].content if state["messages"] else ""
        has_doc  = bool(state.get("has_document"))
        doc_name = state.get("doc_name") or ""
        history  = state.get("chat_history") or ""
        logger.info(f"📋 Planning for: '{query[:60]}' | document_active={has_doc}")

        doc_note = ""
        if has_doc:
            doc_note = (
                f"\n\nA DOCUMENT IS LOADED for this conversation"
                f"{' (' + doc_name + ')' if doc_name else ''}. "
                "Questions about its content must use qa_document."
            )
        hist_note = f"\n\nRecent conversation (background only):\n{history[-1500:]}" if history else ""

        try:
            result = planner.invoke([
                SystemMessage(content=PLAN_PROMPT),
                HumanMessage(content=f"User query: {query}{doc_note}{hist_note}")
            ])
            steps = result.steps
            logger.info(f"Plan: {steps} | Reason: {result.reasoning}")
        except Exception as e:
            fallback = "qa_document" if has_doc and not _is_clearly_non_document(query) else "general_chat"
            logger.warning(f"Planner failed ({e}), defaulting to {fallback}")
            steps = [fallback]

        steps = _enforce_document_routing(steps, query, has_doc)

        return {
            "plan": steps,
            "current_step": 0,
            "step_results": [],
            "reflection_retries": 0,
            "reflection_verdict": ""
        }

    return plan_steps


def make_llm_and_run_node(llm, tools_list):
    """
    Combined LLM + tool execution node.

    Uses structured output (NOT bind_tools/tool_choice) for vLLM compatibility.
    Reads the tool name from the plan, asks the LLM for the query argument via
    structured output, then directly invokes the tool function.

    This avoids the vLLM error:
      'auto tool_choice requires --enable-auto-tool-choice and --tool-call-parser'
    """
    tools_dict     = {t.name: t for t in tools_list}
    query_extractor = llm.with_structured_output(ToolQuery)

    def llm_and_run(state: AgentState) -> dict:
        step_idx   = state.get("current_step", 0)
        plan       = state.get("plan", [])
        step_name  = plan[step_idx] if step_idx < len(plan) else "general_chat"
        base_query = state["messages"][0].content if state["messages"] else ""

        logger.info(f"🤖 Step {step_idx+1}/{len(plan)}: {step_name}")

        # Build context from previous steps
        prev_ctx = ""
        for i, r in enumerate(state.get("step_results", [])):
            prev_ctx += f"\n[Step {i+1} — {r.get('tool','?')}]: {str(r.get('output',''))[:300]}\n"

        system = (
            f"You are a document assistant executing step {step_idx+1} of {len(plan)}.\n"
            f"Current tool: {step_name}\n"
            f"Generate a clear, specific query for this tool based on the user's request."
        )
        if prev_ctx:
            system += f"\n\nPrevious step results:{prev_ctx}"
        if state.get("reflection_verdict") == "retry" and state.get("reflection_retries", 0) > 0:
            system += "\n\nIMPROVEMENT REQUIRED: Generate a more detailed, comprehensive query."

        # Q&A and general chat get the user's EXACT words. The query-extractor LLM used to
        # paraphrase them, which lost the specific terms that retrieval depends on
        # (and cost an extra LLM call per question).
        if step_name in ("qa_document", "general_chat"):
            tool_query = base_query
        else:
            # Get tool query via structured output — no tool_choice needed
            try:
                result     = query_extractor.invoke([
                    SystemMessage(content=system),
                    HumanMessage(content=f"User request: {base_query}")
                ])
                tool_query = result.query
            except Exception as e:
                logger.warning(f"Failed to extract tool query ({e}), falling back to original query")
                tool_query = base_query

        logger.info(f"📝 Tool query for '{step_name}': {tool_query[:100]}")

        # Directly invoke the tool — no bind_tools / tool_choice required
        tool = tools_dict.get(step_name)
        if not tool:
            tool_output = f"[ERROR] Unknown tool: {step_name}"
            logger.error(tool_output)
        else:
            try:
                tool_output = tool.invoke({"query": tool_query})
                if not isinstance(tool_output, str):
                    tool_output = str(tool_output)
            except Exception as e:
                logger.error(f"Tool '{step_name}' execution failed: {e}", exc_info=True)
                tool_output = f"[ERROR] Tool failed: {str(e)}"

        # Build messages so capture_output can read the ToolMessage
        ai_msg   = AIMessage(content=f"Running {step_name}: {tool_query[:100]}")
        tool_msg = ToolMessage(
            content=tool_output,
            tool_call_id=f"call_{step_idx}_{step_name}"
        )
        return {"messages": [ai_msg, tool_msg]}

    return llm_and_run


_KPI_SENTINEL     = "\n<<<KPI_DASHBOARD_START>>>\n"
_KPI_SENTINEL_END = "\n<<<KPI_DASHBOARD_END>>>"
_CHART_SENTINEL     = "\n<<<KPI_CHART_START>>>\n"
_CHART_SENTINEL_END = "\n<<<KPI_CHART_END>>>"
_BIZ_SENTINEL     = "\n<<<BIZ_IMPACT_START>>>\n"
_BIZ_SENTINEL_END = "\n<<<BIZ_IMPACT_END>>>"


def make_capture_node():
    def capture_output(state: AgentState) -> dict:
        plan      = state.get("plan", [])
        step_idx  = state.get("current_step", 0)
        tool_name = plan[step_idx] if step_idx < len(plan) else "unknown"

        tool_output = ""
        for msg in reversed(state["messages"]):
            if type(msg).__name__ == "ToolMessage":
                tool_output = msg.content
                break

        # Sentinels are appended in this order by summarize_document: KPI
        # block, then CHART block, then BIZ block — so they must be stripped
        # in the REVERSE order (BIZ first, then CHART, then KPI), or the
        # later block gets silently dropped along with the "everything
        # before this sentinel" half of an earlier split.
        business_impact_data = state.get("business_impact_data", [])
        if _BIZ_SENTINEL in tool_output:
            parts       = tool_output.split(_BIZ_SENTINEL, 1)
            tool_output = parts[0]
            biz_raw     = parts[1]
            if _BIZ_SENTINEL_END in biz_raw:
                biz_raw = biz_raw.split(_BIZ_SENTINEL_END, 1)[0].strip()
            else:
                biz_raw = biz_raw.strip()
            try:
                business_impact_data = json.loads(biz_raw)
                logger.info(f"🗺️ Business Impact Map data captured ({len(business_impact_data)} row(s))")
            except (json.JSONDecodeError, TypeError) as e:
                logger.error(f"Failed to parse Business Impact Map sentinel JSON: {e}")

        # Extract KPI dashboard chart path sentinel (injected by summarize_document
        # tool) FIRST — it's appended after the KPI markdown sentinel, so it must be
        # stripped before parsing the KPI markdown block out of the same string.
        chart_path = state.get("kpi_chart_path", "")
        if _CHART_SENTINEL in tool_output:
            parts       = tool_output.split(_CHART_SENTINEL, 1)
            tool_output = parts[0]  # everything before the chart sentinel (summary [+ KPI block])
            chart_raw   = parts[1]
            if _CHART_SENTINEL_END in chart_raw:
                chart_path = chart_raw.split(_CHART_SENTINEL_END, 1)[0].strip()
            else:
                chart_path = chart_raw.strip()
            logger.info(f"📈 KPI dashboard chart path captured: {chart_path}")

        # Extract KPI markdown sentinel (injected by summarize_document tool)
        kpi_md = state.get("kpi_dashboard_markdown", "")
        if _KPI_SENTINEL in tool_output:
            parts      = tool_output.split(_KPI_SENTINEL, 1)
            tool_output = parts[0].rstrip()   # Clean summary without sentinel
            kpi_raw    = parts[1]
            if _KPI_SENTINEL_END in kpi_raw:
                kpi_md = kpi_raw.split(_KPI_SENTINEL_END, 1)[0].strip()
            else:
                kpi_md = kpi_raw.strip()
            logger.info(f"📊 KPI dashboard markdown captured ({len(kpi_md)} chars)")
        else:
            tool_output = tool_output.rstrip()

        existing = state.get("step_results", [])
        # If this is a reflection retry for the SAME step (not a new step in
        # the plan), replace the previous attempt instead of appending —
        # otherwise a retried step leaves both its old and new output in
        # step_results, and the final response assembly (which joins every
        # entry together when there's more than one) ends up concatenating
        # multiple attempts at the same summary into one garbled response.
        if existing and existing[-1]["step"] == step_idx:
            logger.info(f"🔁 Replacing previous attempt for step {step_idx+1} ({tool_name}) with retry output")
            existing = existing[:-1]
        logger.info(f"✅ Captured step {step_idx+1} ({tool_name}): {tool_output[:80]}...")
        return {
            "step_results": existing + [{"step": step_idx, "tool": tool_name, "output": tool_output}],
            "kpi_dashboard_markdown": kpi_md,
            "kpi_chart_path": chart_path,
            "business_impact_data": business_impact_data,
        }

    return capture_output


def make_reflect_node(llm):
    reflector    = llm.with_structured_output(ReflectionResult)
    # summarize_document is intentionally skipped: the tool now runs its own
    # internal quality control (1,800-word auto-expansion check, prose
    # grounding check, KPI dashboard reconciliation) and always produces the
    # full 11-section template by design. An external reflector judging it
    # against a generic "chairman summaries should be short" expectation
    # conflicts with that design and forces a full pipeline re-run (text
    # extraction, vision, chunking, embeddings, generation) on every retry —
    # extremely expensive, and it directly disagrees with the intended format.
    SKIP_TOOLS   = {"generate_chart", "generate_ppt", "extract_tables", "general_chat", "summarize_document"}

    def reflect_on_output(state: AgentState) -> dict:
        plan      = state.get("plan", [])
        step_idx  = state.get("current_step", 0)
        tool_name = plan[step_idx] if step_idx < len(plan) else ""
        retries   = state.get("reflection_retries", 0)

        if tool_name in SKIP_TOOLS:
            logger.info(f"⏭️  Skipping reflection for {tool_name}")
            return {"reflection_verdict": "pass", "reflection_retries": retries}

        if retries >= 2:
            logger.warning("⚠️  Max retries — forcing pass")
            return {"reflection_verdict": "pass", "reflection_retries": retries}

        step_results = state.get("step_results", [])
        last_output  = step_results[-1]["output"] if step_results else ""

        try:
            result = reflector.invoke([
                SystemMessage(content=REFLECT_PROMPT),
                HumanMessage(content=(
                    f"Tool: {tool_name}\n"
                    f"Query: {state['messages'][0].content if state['messages'] else ''}\n"
                    f"Output:\n{last_output}"
                ))
            ])
            logger.info(f"🔍 Reflect: {result.verdict} | {result.reason}")
            if result.verdict == "retry":
                return {
                    "reflection_verdict": "retry",
                    "reflection_retries": retries + 1
                }
            return {"reflection_verdict": "pass", "reflection_retries": retries}
        except Exception as e:
            logger.warning(f"Reflection failed ({e}) — defaulting pass")
            return {"reflection_verdict": "pass", "reflection_retries": retries}

    return reflect_on_output


def make_advance_node():
    def advance_step(state: AgentState) -> dict:
        return {
            "current_step":       state.get("current_step", 0) + 1,
            "reflection_retries": 0,
            "reflection_verdict": ""
        }
    return advance_step


# ─────────────────────────────────────────────────────────────────
# 5. ROUTING FUNCTIONS
# ─────────────────────────────────────────────────────────────────

def route_after_reflect(state: AgentState) -> str:
    return "llm_and_run" if state.get("reflection_verdict") == "retry" else "advance_step"


def route_after_advance(state: AgentState) -> str:
    plan    = state.get("plan", [])
    current = state.get("current_step", 0)
    return "llm_and_run" if current < len(plan) else END


# ─────────────────────────────────────────────────────────────────
# 6. GRAPH BUILDER
# ─────────────────────────────────────────────────────────────────

def build_graph(llm, tools_list):
    graph = StateGraph(AgentState)

    # llm_and_run: combined node — no bind_tools/tool_choice, vLLM compatible
    graph.add_node("plan_steps",     make_plan_node(llm))
    graph.add_node("llm_and_run",    make_llm_and_run_node(llm, tools_list))
    graph.add_node("capture_output", make_capture_node())
    graph.add_node("reflect",        make_reflect_node(llm))
    graph.add_node("advance_step",   make_advance_node())

    graph.set_entry_point("plan_steps")
    graph.add_edge("plan_steps",     "llm_and_run")
    graph.add_edge("llm_and_run",    "capture_output")
    graph.add_edge("capture_output", "reflect")

    graph.add_conditional_edges(
        "reflect",
        route_after_reflect,
        {"llm_and_run": "llm_and_run", "advance_step": "advance_step"}
    )

    graph.add_conditional_edges(
        "advance_step",
        route_after_advance,
        {"llm_and_run": "llm_and_run", END: END}
    )

    return graph.compile()


# ─────────────────────────────────────────────────────────────────
# 7. MAIN ORCHESTRATOR CLASS
# ─────────────────────────────────────────────────────────────────

class LocalOrchestrator:
    """
    LangGraph Orchestrator — Level 3.
    Drop-in replacement for Strands Agent.
    api/app.py needs ZERO changes.
    """

    def __init__(self):
        logger.info("Initializing LangGraph Orchestrator (Level 3) with Apex-Coder-Max...")

        apex_base_url = os.getenv("APEX_CODER_MAX_BASE_URL", "").rstrip("/")
        apex_api_key  = os.getenv("APEX_CODER_MAX_API_KEY", "")
        apex_model    = os.getenv("APEX_CODER_MAX_MODEL", "apex-coder-max")
        apex_endpoint = os.getenv("APEX_CODER_MAX_ENDPOINT", "/apex-coder-max/v1/chat/completions")
        verify_ssl    = os.getenv("APEX_CODER_MAX_VERIFY_SSL", "true").lower() not in ("false", "0", "no")

        if not apex_base_url:
            raise ValueError("APEX_CODER_MAX_BASE_URL not set in .env")
        if not apex_api_key:
            raise ValueError("APEX_CODER_MAX_API_KEY not set in .env")

        # Build the full endpoint URL (base + path)
        full_base_url = f"{apex_base_url}{apex_endpoint}"
        # ChatOpenAI expects the base_url WITHOUT the /chat/completions suffix
        # We strip it if present so langchain can append it automatically
        if full_base_url.endswith("/chat/completions"):
            openai_base = full_base_url[: -len("/chat/completions")]
        else:
            openai_base = full_base_url

        import httpx
        http_client = httpx.Client(verify=verify_ssl)

        self.llm = ChatOpenAI(
            model=apex_model,
            openai_api_key=apex_api_key,
            openai_api_base=openai_base,
            temperature=0.1,
            max_tokens=4096,
            http_client=http_client,
        )
        logger.info(f"✅ Orchestrator → Apex-Coder-Max | model={apex_model} | base={openai_base}")

    async def execute(
        self,
        query:             str,
        files:             List[str],
        selected_doc_ids:  List[int] = None,
        original_filename: str       = None,
        ppt_theme:         str       = None,
        session_id:        str       = None,
        chat_history:      str       = None
    ) -> Dict[str, Any]:
        """
        Execute multi-step orchestrated workflow.
        ✅ Identical signature to old Strands orchestrator.
        ✅ Identical return shapes — frontend unchanged.
        """
        logger.info(f"▶ Execute | query='{query[:80]}' | files={files} | session={session_id}")
        logger.info(f"🔍 DEBUG: session_id={session_id}")

        try:
            # ── Extract original query (strip session context if appended) ──
            # BUG FIX: this used to look for the literal string
            # "[Context from previous conversation:" and take everything
            # BEFORE it as the real query — but session_integration.py
            # actually prepends history using a different marker
            # ("[PREVIOUS CONVERSATION - for background/reference only...")
            # and puts the ACTUAL new message AFTER a "CURRENT REQUEST"
            # marker, not before a context marker. Since the old check
            # never matched, the entire prepended history block (plus its
            # own meta-instructions) was passed straight through as
            # "original_query" into every fast-path tool call and every
            # keyword/intent check below — which is why follow-up
            # messages (especially to general_chat) could come back
            # confused: the model was being handed old conversation text
            # dressed up as the current instruction.
            _CURRENT_REQUEST_MARKER = "CURRENT REQUEST (this is what to act on now):\n"
            original_query = query
            history_text = (chat_history or "").strip()
            if _CURRENT_REQUEST_MARKER in query:
                head, tail = query.split(_CURRENT_REQUEST_MARKER, 1)
                original_query = tail.strip()
                if not history_text:
                    history_text = head.strip()
                logger.info(f"Extracted original query: '{original_query}'")

            query_lower = original_query.lower()

            # ── Get conversation context (kept from old orchestrator) ──
            context = None
            if session_id:
                context = get_context(session_id)
                logger.info(f"Session context: messages={context.message_count}, last_tool={context.last_tool_used}")

            # ── Document memory (follow-up support) ──
            # A file uploaded in this turn becomes the session's active document right
            # away (even if the tool later fails), together with its ORIGINAL filename -
            # the registry key that stops Q&A from re-indexing the PDF on every message.
            if files and context:
                context.update(file_path=files[0], filename=original_filename)

            # Reuse the earlier upload when this turn has no file. Don't override a
            # document the user explicitly picked in the sidebar this turn.
            if (not files and not selected_doc_ids and context and context.last_file_path
                    and os.path.exists(context.last_file_path)):
                files = [context.last_file_path]
                if not original_filename:
                    original_filename = context.last_filename
                logger.info(f"Using file from context: {context.last_file_path} ({original_filename})")

            if not selected_doc_ids and context and context.last_doc_id:
                selected_doc_ids = [context.last_doc_id]

            # ─────────────────────────────────────────────────────────
            # FAST PATHS (kept from old orchestrator for correctness)
            # ─────────────────────────────────────────────────────────

            # Fast Path 1: Email / message writing → always General Chat
            email_patterns = [
                r"write.*email", r"write.*mail", r"write.*letter", r"write.*message",
                r"compose.*email", r"draft.*email", r"draft.*letter",
                r"sick.*leave", r"leave.*application", r"resignation",
                r"apology.*email", r"thank.*you.*email", r"formal.*email",
                r"professional.*email",
            ]
            is_email = any(re.search(p, query_lower) for p in email_patterns)

            # Fast Path 2: Math
            # BUG FIX: this used to fire on ANY "digit-operator-digit" shape
            # with no has_files guard — which means it matched things like
            # "FY2023-24", "pages 48-50", "Section 17-20" (hyphen counts as
            # the "-" operator) and hijacked the query straight to
            # general_chat even when a real document was attached, silently
            # ignoring it. That's exactly the phrasing this tool's own
            # documents use constantly (fiscal-year and page/section
            # ranges), so it was misrouting a large share of real document
            # requests. Now gated the same way general_kw already is below:
            # only treat it as a bare-math fast path when there's no file
            # in play, so a document request always reaches the file-aware
            # planning path regardless of what numbers happen to appear in it.
            has_files    = bool(files and len(files) > 0)
            # A document is "active" if there is a file OR a sidebar/remembered doc id.
            # (Before, only a file counted, so with a selected/remembered document
            # words like "explain" were still hijacked into plain general chat.)
            has_document = has_files or bool(selected_doc_ids)
            is_math   = (not has_document) and bool(re.search(r'\d+\s*[\+\-\*\/]\s*\d+', query_lower))

            # Fast Path 3: General knowledge (no files)
            general_kw = [
                "calculate", "solve", "compute", "write code", "write a code",
                "write a program", "write me a program", "write me code",
                "code for", "function to", "write a script", "write me a script",
                "python code", "generate code", "give me code", "give me a code",
                "code snippet", "hello", "hi there", "hey", "good morning",
                "explain", "define", "meaning of", "translate"
            ]
            # Broader regex net: catches any "<action> ... <code/program/script/function>"
            # phrasing the fixed keyword list above doesn't literally spell out
            # (e.g. "write a code", "generate a python script", "give me a function that...").
            coding_request_pattern = re.search(
                r'\b(write|generate|give me|create|make)\b[^.?!]{0,25}\b(code|program|script|function|algorithm)\b',
                query_lower
            )
            is_general_kw   = any(k in query_lower for k in general_kw) or bool(coding_request_pattern)

            if is_email or is_math or (is_general_kw and (not has_document or bool(coding_request_pattern))):
                from tools.general_chat_tool.controller import GeneralChatTool
                tone = "professional"
                if any(w in query_lower for w in ["casual", "friendly", "informal"]):
                    tone = "casual"
                elif any(w in query_lower for w in ["formal", "formally", "official"]):
                    tone = "formal"
                # Writing about the document ("write an email about this report") gets
                # relevant excerpts; unrelated writing does not.
                doc_ctx = None
                if is_email and has_document and _DOC_REF_RE.search(original_query):
                    try:
                        from tools.qa_tool.workflow import get_qa_workflow
                        doc_ctx = get_qa_workflow().retrieve_context_text(
                            original_query,
                            file_path=files[0] if files else None,
                            selected_doc_ids=selected_doc_ids,
                            original_filename=original_filename,
                            session_id=session_id,
                        ) or None
                    except Exception as e:
                        logger.warning(f"Could not fetch document context for writing task: {e}")
                result = GeneralChatTool().execute(
                    query=original_query, tone=tone,
                    history=history_text, document_context=doc_ctx
                )
                return {
                    "success":        result.get("success", False),
                    "result":         result.get("response", ""),
                    "files_processed": 0,
                    "tools_used":     ["general_chat"],
                    "sources":        []
                }

            # Fast Path 4: No files + PPT request from selected docs
            ppt_kw = ["ppt", "presentation", "slide", "deck", "powerpoint"]
            is_ppt = any(k in query_lower for k in ppt_kw)
            if not has_files and is_ppt and selected_doc_ids:
                from tools.ppt_generation_tool.controller import PPTGenerationTool
                from services.rag.qdrant_service import QdrantClientService
                from services.db.document_registry import DocumentRegistry

                registry = DocumentRegistry.get_instance()
                doc_id   = selected_doc_ids[0]
                doc_info = registry.find_by_doc_id(doc_id)
                doc_name = doc_info['filename'] if doc_info else f"Document_{doc_id}"

                qdrant = QdrantClientService()
                chunks = qdrant.get_chunks_by_doc_id(doc_id, limit=50)
                if not chunks:
                    return {"success": False, "error": f"No content found for: {doc_name}"}

                doc_text = "\n\n".join([c.get("text", "") for c in chunks if c.get("text")])
                with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
                    f.write(doc_text)
                    temp_path = f.name

                result = PPTGenerationTool().execute(
                    query=original_query, file_path=temp_path,
                    original_filename=doc_name, theme_name=ppt_theme
                )
                try:
                    os.remove(temp_path)
                except:
                    pass

                if result.get("success"):
                    return {
                        "success":        True,
                        "result":         result.get("summary", "Presentation generated"),
                        "pptx_path":      result.get("pptx_path"),
                        "files_processed": 0,
                        "tools_used":     ["generate_ppt"]
                    }
                return {"success": False, "error": result.get("error", "PPT generation failed")}

            # Fast Path 5: No files + no selected docs → route by whether the
            # query is actually about "a document" or is general knowledge.
            #
            # NOTE: don't rely solely on IntentClassifier's "qa" bucket here —
            # it triggers on ubiquitous words like "what"/"is"/"how" (built for
            # document questions), so "what is AI?" scores higher as "qa" than
            # "general" even though there's no document to search. Since we're
            # already inside the no-file/no-doc branch, the deciding signal is
            # simply: did the user actually reference a document/file at all?
            if not has_files and not selected_doc_ids:
                doc_reference_pattern = re.search(
                    r'\b(document|file|pdf|report|attach(ed|ment)?|upload(ed)?|'
                    r'this\s+doc|the\s+doc|paper|spreadsheet|presentation\s+i|'
                    r'ppt\s+i)\b',
                    query_lower
                )
                from mcp_server.intent_classifier import classify_intent
                intent_result = classify_intent(original_query)
                is_general_intent = intent_result.get("intent") == "general"

                if is_general_intent or not doc_reference_pattern:
                    from tools.general_chat_tool.controller import GeneralChatTool
                    result = GeneralChatTool().execute(
                        query=original_query, tone="professional", history=history_text
                    )
                    return {
                        "success":        result.get("success", False),
                        "result":         result.get("response", ""),
                        "files_processed": 0,
                        "tools_used":     ["general_chat"],
                        "sources":        []
                    }

                from tools.qa_tool.controller import QATool
                result = QATool().execute(
                    query=original_query, file_path=None,
                    selected_doc_ids=selected_doc_ids, original_filename=None,
                    session_id=session_id, chat_history=history_text
                )
                if result.get("success"):
                    return {
                        "success":        True,
                        "result":         result.get("answer", "No answer generated"),
                        "files_processed": 0,
                        "tools_used":     ["qa_document"],
                        "doc_id":         result.get("doc_id"),
                        "sources":        result.get("sources", [])
                    }
                return {"success": False, "error": result.get("error", "Q&A failed")}

            # ─────────────────────────────────────────────────────────
            # LANGGRAPH AGENTIC PATH (files available)
            # ─────────────────────────────────────────────────────────
            runtime: Dict[str, Any] = {}
            tools_list = make_tools(
                files=files,
                session_id=session_id or "",
                selected_doc_ids=selected_doc_ids or [],
                original_filename=original_filename or "",
                ppt_theme=ppt_theme or "",
                chat_history=history_text,
                runtime=runtime
            )

            graph = build_graph(self.llm, tools_list)

            initial_state: AgentState = {
                "messages":              [HumanMessage(content=original_query)],
                "files":                 files,
                "session_id":            session_id or "",
                "selected_doc_ids":      selected_doc_ids or [],
                "original_filename":     original_filename or "",
                "ppt_theme":             ppt_theme or "",
                "has_document":          has_document,
                "doc_name":              original_filename or "",
                "chat_history":          history_text,
                "plan":                  [],
                "current_step":          0,
                "step_results":          [],
                "reflection_retries":    0,
                "reflection_verdict":    "",
                "final_result":          {},
                "kpi_dashboard_markdown": "",  # Populated by capture_output when summarize_document runs
                "kpi_chart_path":        "",  # Populated by capture_output when summarize_document runs
                "business_impact_data":  [],  # Populated by capture_output when summarize_document runs
            }

            result_state = await graph.ainvoke(initial_state)

            # Remember which indexed document this session is talking about, so every
            # later question / summary / PPT keeps using it without a re-upload.
            if context and runtime.get("doc_id") is not None:
                try:
                    context.update(doc_id=int(runtime["doc_id"]))
                except (TypeError, ValueError):
                    pass

            step_results = result_state.get("step_results", [])
            plan         = result_state.get("plan", [])
            tools_used   = [r["tool"] for r in step_results]

            logger.info(f"✅ Done | plan={plan} | tools_used={tools_used}")

            # ── Build return dict matching old orchestrator's shapes exactly ──
            if not step_results:
                # Fallback: extract from last AI message
                last_ai = next(
                    (m for m in reversed(result_state["messages"])
                     if isinstance(m, AIMessage) and m.content),
                    None
                )
                text = last_ai.content if last_ai else "No output generated."
                return {"success": True, "result": text, "files_processed": len(files), "tools_used": [], "sources": []}

            # Single tool used
            if len(step_results) == 1:
                tool_name   = step_results[0]["tool"]
                tool_output = step_results[0]["output"]

                # Update conversation context (same as old orchestrator)
                if context:
                    context.update(tool=tool_name, file_path=files[0] if files else None, query=original_query)

                # Return shapes matched per tool (identical to old orchestrator)
                if tool_name == "generate_ppt":
                    pptx_path = ""
                    summary   = tool_output
                    if "PPT_PATH:" in tool_output:
                        parts     = tool_output.split("|SUMMARY:")
                        pptx_path = parts[0].replace("PPT_PATH:", "").strip()
                        summary   = parts[1].strip() if len(parts) > 1 else "Presentation generated."
                    return {
                        "success":        True,
                        "result":         summary,
                        "pptx_path":      pptx_path,
                        "files_processed": len(files),
                        "tools_used":     [tool_name]
                    }

                if tool_name == "generate_chart":
                    image_path = ""
                    if "Chart generated at: " in tool_output:
                        image_path = tool_output.replace("Chart generated at: ", "").strip()
                    return {
                        "success":        True,
                        "result":         tool_output,
                        "image_path":     image_path,
                        "files_processed": len(files),
                        "tools_used":     [tool_name],
                        "file_type":      "data"
                    }

                if tool_name == "extract_tables":
                    return {
                        "success":        True,
                        "result":         tool_output,
                        "files_processed": len(files),
                        "tools_used":     [tool_name]
                    }

                if tool_name == "qa_document":
                    return {
                        "success":        True,
                        "result":         tool_output,
                        "files_processed": len(files),
                        "tools_used":     [tool_name],
                        "doc_id":         runtime.get("doc_id"),
                        "sources":        []
                    }

                # summarize_document or anything else
                kpi_md         = result_state.get("kpi_dashboard_markdown", "")
                kpi_chart_path = result_state.get("kpi_chart_path", "")
                business_impact_data = result_state.get("business_impact_data", [])
                return_dict = {
                    "success":              True,
                    "result":              tool_output,
                    "files_processed":     len(files),
                    "tools_used":          [tool_name],
                    "metadata":            {
                        "kpi_dashboard_markdown": kpi_md,
                        "business_impact_data":   business_impact_data,
                    }
                }
                # Surface the KPI dashboard chart (risk/action/decision bar charts)
                # via the same image_path field generate_chart uses — the API layer
                # (charts/api/app.py) already converts any image_path to a servable URL.
                if kpi_chart_path:
                    return_dict["image_path"] = kpi_chart_path
                    return_dict["file_type"]  = "data"
                return return_dict

            # If the final step produces a standalone deliverable (PPT, chart), show ONLY
            # that deliverable's own output to the user — earlier steps (e.g. summarize_document)
            # were internal context-gathering for that deliverable, not a separate thing the
            # user asked to see. This avoids returning "chairman summary + PPT" when only a
            # PPT was requested.
            TERMINAL_DELIVERABLE_TOOLS = {"generate_ppt", "generate_chart"}
            last_tool_check = step_results[-1]["tool"]

            if last_tool_check in TERMINAL_DELIVERABLE_TOOLS:
                last_output = step_results[-1]["output"]
                kpi_md = result_state.get("kpi_dashboard_markdown", "")
                business_impact_data = result_state.get("business_impact_data", [])
                multi_step_outputs = {
                    f"step_{i+1}_{r['tool']}": r["output"]
                    for i, r in enumerate(step_results)
                }

                if context:
                    context.update(tool=last_tool_check, file_path=files[0] if files else None, query=original_query)

                if last_tool_check == "generate_ppt":
                    pptx_path = ""
                    summary   = last_output
                    if "PPT_PATH:" in last_output:
                        parts     = last_output.split("|SUMMARY:")
                        pptx_path = parts[0].replace("PPT_PATH:", "").strip()
                        summary   = parts[1].strip() if len(parts) > 1 else "Presentation generated."
                    return {
                        "success":            True,
                        "result":             summary,
                        "pptx_path":          pptx_path,
                        "files_processed":    len(files),
                        "tools_used":         tools_used,
                        "multi_step_outputs": multi_step_outputs,
                        "metadata":           {
                            "kpi_dashboard_markdown": kpi_md,
                            "business_impact_data":   business_impact_data,
                        }
                    }

                else:  # generate_chart
                    image_path = ""
                    if "Chart generated at: " in last_output:
                        image_path = last_output.replace("Chart generated at: ", "").strip()
                    return {
                        "success":            True,
                        "result":             last_output,
                        "image_path":         image_path,
                        "files_processed":    len(files),
                        "tools_used":         tools_used,
                        "multi_step_outputs": multi_step_outputs,
                        "file_type":          "data",
                        "metadata":           {
                            "kpi_dashboard_markdown": kpi_md,
                            "business_impact_data":   business_impact_data,
                        }
                    }

            # Multiple tools (multi-step), no terminal deliverable at the end — combine outputs
            if context:
                context.update(tool=tools_used[-1], file_path=files[0] if files else None, query=original_query)

            combined_result  = "\n\n".join(
                f"**{r['tool'].replace('_', ' ').title()}:**\n{r['output']}"
                for r in step_results
            )
            multi_step_outputs = {
                f"step_{i+1}_{r['tool']}": r["output"]
                for i, r in enumerate(step_results)
            }

            # If last step was PPT, extract pptx_path
            last_tool   = step_results[-1]["tool"]
            last_output = step_results[-1]["output"]
            kpi_md         = result_state.get("kpi_dashboard_markdown", "")
            kpi_chart_path = result_state.get("kpi_chart_path", "")
            business_impact_data = result_state.get("business_impact_data", [])
            base_return = {
                "success":             True,
                "result":              combined_result,
                "files_processed":     len(files),
                "tools_used":          tools_used,
                "multi_step_outputs":  multi_step_outputs,
                "sources":             [],
                "metadata":            {
                    "kpi_dashboard_markdown": kpi_md,
                    "business_impact_data":   business_impact_data,
                }
            }
            if kpi_chart_path:
                base_return["image_path"] = kpi_chart_path
                base_return["file_type"]  = "data"
            if last_tool == "generate_ppt" and "PPT_PATH:" in last_output:
                parts = last_output.split("|SUMMARY:")
                base_return["pptx_path"] = parts[0].replace("PPT_PATH:", "").strip()
            if last_tool == "generate_chart" and "Chart generated at: " in last_output:
                base_return["image_path"] = last_output.replace("Chart generated at: ", "").strip()
                base_return["file_type"]  = "data"

            return base_return

        except Exception as e:
            logger.error(f"Orchestration failed: {e}", exc_info=True)
            return {"success": False, "error": str(e)}


# Singleton — same as old orchestrator
orchestrator = LocalOrchestrator()
