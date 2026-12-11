import json
import logging
import re
from typing import Dict, Any

from core.llm_client import HybridLLMClient
from utils.chunker import Chunker
from config.settings import settings

logger = logging.getLogger(__name__)

METADATA_EXTRACTION_PROMPT = """\
You are an expert financial and legal compliance analyst. 
Read the following document text and extract the required metadata.

Do NOT hallucinate. Use ONLY the provided document text. 
Return your response EXACTLY in the following JSON format:

{{
  "violation_type": "...",
  "keywords": ["...", "..."],
  "named_entities": ["...", "..."],
  "authority": "...",
  "department": "...",
  "published_date": "...",
  "circular_no": "...",
  "case_id": "...",
  "stage": "...",
  "status": "..."
}}

If a piece of metadata is not present or cannot be determined, output an empty string "". For lists, output an empty list [].

OUTPUT JSON ONLY. Do not include any conversational text, markdown formatting, or explanations. Start your output with {{ and end with }}.

Document Text:
{text}
"""

FINAL_SUMMARY_PROMPT = """\
You are an expert financial and legal compliance analyst.
Read the following text and provide a single comprehensive, detailed executive summary paragraph of exactly 5-8 meaningful sentences (approximately 80-150 words). 

You MUST adhere to these strict rules:
1. Summarize ONLY the current circular provided below. Never use outside information or information from other circulars. Do NOT hallucinate.
2. Keep the summary focused on the main objective, regulatory changes, compliance requirements, important dates, affected entities, penalties (if any), and key actions.
3. If the circular contains limited information, still generate a complete and meaningful summary instead of a one-line response, but do not hallucinate details.
4. Avoid unnecessary repetition.
5. Avoid generic introductory sentences (e.g. "This circular discusses...", "Here is a summary..."). Start immediately with the substantive facts.
6. Do NOT include any markdown headings (like ##), bullet points, or decorative formatting. Output plain paragraph text only.
7. Do NOT end with "..." and ensure you produce complete sentences.
8. Maintain a consistent length across all summaries.

Document Text:
{text}
"""

CHUNK_SUMMARY_PROMPT = """\
You are a financial and legal compliance analyst. Read the following section of a larger document.
Extract and summarize the key facts, compliance points, entities, and dates mentioned in this specific section.
Focus on identifying the main purpose, key changes, important dates, affected entities, and required compliance actions in detail.

CRITICAL INSTRUCTION: If this text section only contains boilerplate, signature blocks, tables of contents, or completely irrelevant information, you MUST reply with exactly the word "SKIPPED". Do NOT hallucinate information.

Do not include conversational text.

Document Section:
{text}
"""

# ── Inspection-specific prompts ───────────────────────────────────────────
# These are purpose-built for short structured Oracle rows (3-10 lines).
# They must NOT ask for "circular purpose" / "key changes" / "deadlines" —
# fields that don't exist in inspection case records and cause the model to
# output a refusal paragraph instead of a useful summary.

INSPECTION_SUMMARY_PROMPT = """\
You are a regulatory compliance analyst reviewing an inspection case record from a stock exchange enforcement database.

The record below is a structured inspection case entry. Write exactly 4-5 concise factual sentences that summarise this case.

Your summary MUST cover (where the data is present):
1. The member firm name and member code under inspection.
2. The case ID and the current stage of the case.
3. The nature of the violation or regulatory concern cited.
4. Any query or additional detail mentioned about the violation.
5. The overall regulatory significance or compliance implication of this case.

RULES:
- Use ONLY information present in the record below. Do NOT add anything that is not stated.
- Do NOT complain about missing fields or say data is insufficient.
- Do NOT use bullet points or numbering — write in flowing paragraph prose.
- Do NOT begin with meta-commentary like "Here is a summary" — start directly with the substance.
- Keep each sentence specific and informative, not vague.

Inspection Case Record:
{text}
"""

INSPECTION_METADATA_PROMPT = """\
You are a regulatory compliance analyst. Read the following inspection case record and extract the required metadata.

Do NOT hallucinate. Use ONLY the provided text.
Return your response EXACTLY in the following JSON format:

{{
  "violation_type": "...",
  "case_id": "...",
  "stage": "...",
  "member_name": "...",
  "member_code": "...",
  "keywords": ["...", "..."],
  "named_entities": ["...", "..."]
}}

If a field is not present or cannot be determined, output an empty string "". For lists, output an empty list [].
OUTPUT JSON ONLY. Do not include any conversational text, markdown formatting, or explanations. Start your output with {{ and end with }}.

Inspection Case Record:
{text}
"""

PREAMBLE_PATTERNS = [
    r'^\s*(here (is|\'s|are)|below (is|\'s|are)|the following (is|are))[^.:]{0,120}[:\-]\s*',
    r'^\s*(sure|certainly|of course)[,!]?\s*',
]

# Numbers/dates worth checking for exact grounding in the source (compliance-critical figures)
_NUMERIC_PATTERN = re.compile(r'\b\d[\d,]*\.?\d*%?\b')

# Thinking-enabled models (e.g. Qwen3 in default mode) wrap their reasoning in this block
# before the actual answer. It must be stripped before any JSON parsing or text cleanup.
_THINK_TAG_PATTERN = re.compile(r'<think>.*?</think>', re.DOTALL | re.IGNORECASE)


class DocumentSummarizer:
    MAX_REDUCE_PASSES = 6
    CHARS_PER_TOKEN = 3.5
    HEADROOM_TOKENS = 900
    MIN_SUMMARY_WORDS = 120          # target from the circular prompt (150) minus some tolerance
    MIN_SUMMARY_WORDS_INSPECTION = 15  # inspection rows are short; don't trigger retry for brevity
    GROUNDING_WARN_THRESHOLD = 0.6   # below this, flag summary as possibly ungrounded

    def __init__(self):
        self._client = HybridLLMClient()
        self.num_ctx = getattr(self._client, 'num_ctx', None) or settings.ollama_num_ctx
        self.budget_chars = int((self.num_ctx - self.HEADROOM_TOKENS) * self.CHARS_PER_TOKEN)
        # Ensure budget isn't negative or too small if heavily constrained
        if self.budget_chars < 1000:
            self.budget_chars = 1000

    def summarize_and_extract(self, text: str, document_type: str = "circular") -> Dict[str, Any]:
        """
        Summarize and extract metadata from a document.

        Args:
            text: The raw document/record text.
            document_type: "circular" (default) for long regulatory PDFs, or
                           "inspection" for short structured Oracle case rows.
                           The two types use different prompts and length targets.
        """
        if not text or not text.strip():
            return self._empty_result()

        logger.info(
            f"[DocumentSummarizer] Starting summarization. type={document_type}, "
            f"doc_length={len(text)} chars, budget={self.budget_chars} chars."
        )

        # ── Inspection path: short structured rows, no map-reduce ──────────
        if document_type == "inspection":
            metadata = self._extract_metadata(text[:self.budget_chars], document_type="inspection")
            summary = self._generate_final_summary(text, document_type="inspection")

            grounding_score = self._check_grounding(summary, text)
            numeric_check = self._check_numeric_fidelity(summary, text)

            if grounding_score < self.GROUNDING_WARN_THRESHOLD:
                logger.warning(
                    f"[DocumentSummarizer] Low grounding score ({grounding_score:.2f}) on inspection summary."
                )
            if numeric_check["unsupported_numbers"]:
                logger.warning(
                    f"[DocumentSummarizer] Inspection summary has unsupported numbers: "
                    f"{numeric_check['unsupported_numbers']}"
                )

            metadata["summary"] = summary
            metadata["summary_grounding_score"] = round(grounding_score, 2)
            metadata["summary_unsupported_numbers"] = numeric_check["unsupported_numbers"]
            return metadata

        # ── Circular path (original behaviour, unchanged) ──────────────────
        # 1. Extract Metadata using the original text (up to budget limit to avoid truncation)
        metadata_text = text[:self.budget_chars]
        metadata = self._extract_metadata(metadata_text)
        
        # 2. Generate Final Summary
        if len(text) <= self.budget_chars:
            logger.info("[DocumentSummarizer] Single-pass path: document fits in budget.")
            final_text = text
        else:
            logger.info("[DocumentSummarizer] Map-reduce path triggered.")
            final_text = self._map_reduce_text(text)

        summary = self._generate_final_summary(final_text)

        # 3. Lightweight automated checks so you can flag summaries worth a human look,
        #    instead of trusting every LLM output blindly.
        grounding_score = self._check_grounding(summary, final_text)
        numeric_check = self._check_numeric_fidelity(summary, final_text)

        if grounding_score < self.GROUNDING_WARN_THRESHOLD:
            logger.warning(
                f"[DocumentSummarizer] Low grounding score ({grounding_score:.2f}) — "
                f"summary may not be well supported by the source text."
            )
        if numeric_check["unsupported_numbers"]:
            logger.warning(
                f"[DocumentSummarizer] Summary contains numbers/dates not found verbatim in the "
                f"source text: {numeric_check['unsupported_numbers']} — possible hallucination."
            )

        # 4. Combine and return
        metadata["summary"] = summary
        metadata["summary_grounding_score"] = round(grounding_score, 2)
        metadata["summary_unsupported_numbers"] = numeric_check["unsupported_numbers"]
        return metadata

    @staticmethod
    def _strip_think_tags(text: str) -> str:
        """Remove <think>...</think> reasoning blocks emitted by thinking-enabled models
        (e.g. Qwen3 with thinking mode on) before any further parsing or cleaning happens.
        Must run BEFORE JSON extraction and BEFORE _clean_response, since the reasoning
        block can itself contain braces, quotes, or phrases that would confuse both."""
        if not text:
            return text
        cleaned = _THINK_TAG_PATTERN.sub('', text)
        # Fallback: if generation got cut off mid-thought and the closing tag never arrived,
        # drop everything from the opening tag onward rather than leak partial reasoning.
        if '<think>' in cleaned.lower():
            cleaned = re.split(r'<think>', cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
        return cleaned.strip()

    @staticmethod
    def _clean_response(text: str) -> str:
        """Strip conversational preambles/meta-commentary some models prepend despite instructions
        (e.g. 'Here is a comprehensive summary that meets the requirements:')."""
        logger.debug(f"[DocumentSummarizer] _clean_response input length: {len(text)} chars")
        logger.debug(f"[DocumentSummarizer] _clean_response input tail: {text[-200:]}")
        cleaned = text.strip()
        if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
            cleaned = cleaned[1:-1].strip()
        for pattern in PREAMBLE_PATTERNS:
            cleaned = re.sub(pattern, '', cleaned, count=1, flags=re.IGNORECASE)

        # Remove thinking process blocks and prompt instructions
        # Remove <think> tags and their content
        cleaned = re.sub(r'<think>.*?</think>', '', cleaned, flags=re.DOTALL | re.IGNORECASE)

        # Remove thinking process markers and all content until we find the actual summary
        # This handles cases where the LLM includes its internal reasoning before the answer
        think_process_pattern = r'Here\'s a thinking process:.*?(?=\n\nThe |(?=\n\n[A-Z])|(?=\n\n[0-9]\.))'
        cleaned = re.sub(think_process_pattern, '', cleaned, flags=re.DOTALL | re.IGNORECASE)

        # Remove all **Analyze User Input:** style markers and their content blocks
        cleaned = re.sub(r'\*\*Analyze User Input:\*\*.*?(?=\n\n\*\*|(?=\n\n[0-9]\.))', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'\*\*Role:\*\*.*?(?=\n\n\*\*|(?=\n\n[0-9]\.))', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'\*\*Task:\*\*.*?(?=\n\n\*\*|(?=\n\n[0-9]\.))', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'\*\*Strict Rules:\*\*.*?(?=\n\n\*\*|(?=\n\n[0-9]\.))', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'\*\*Document Text:\*\*.*?(?=\n\n\*\*|(?=\n\n[0-9]\.))', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'\*\*Check Constraints:\*\*.*?(?=\n\n\*\*|(?=\n\n[0-9]\.))', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'\*\*Extract Key Information:\*\*.*?(?=\n\n\*\*|(?=\n\n[0-9]\.))', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'\*\*Draft Summary:\*\*.*?(?=\n\n\*\*|(?=\n\n[0-9]\.))', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'\*\*Draft Construction.*?(?=\n\n\*\*|(?=\n\n[0-9]\.))', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'\*\*Analyze Document Text.*?(?=\n\n\*\*|(?=\n\n[0-9]\.))', '', cleaned, flags=re.DOTALL | re.IGNORECASE)

        # Remove numbered analysis sections and their content
        cleaned = re.sub(r'^\s*[0-9]+\.\s*Analyze.*?(?=\n\n[0-9]+\.|\n\n\*\*|$)', '', cleaned, flags=re.MULTILINE | re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r'^\s*[0-9]+\.\s*Check.*?(?=\n\n[0-9]+\.|\n\n\*\*|$)', '', cleaned, flags=re.MULTILINE | re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r'^\s*[0-9]+\.\s*Extract.*?(?=\n\n[0-9]+\.|\n\n\*\*|$)', '', cleaned, flags=re.MULTILINE | re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r'^\s*[0-9]+\.\s*Draft.*?(?=\n\n[0-9]+\.|\n\n\*\*|$)', '', cleaned, flags=re.MULTILINE | re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r'^\s*[0-9]+\.\s*Mental Refinement.*?(?=\n\n[0-9]+\.|\n\n\*\*|$)', '', cleaned, flags=re.MULTILINE | re.IGNORECASE | re.DOTALL)

        # Remove any remaining numbered sections (more general pattern)
        cleaned = re.sub(r'^\s*[0-9]+\.\s.*?(?=\n\n[0-9]+\.|\n\n\*\*|$)', '', cleaned, flags=re.MULTILINE | re.IGNORECASE | re.DOTALL)

        # Remove "Extract Key Information from Document" style headers
        cleaned = re.sub(r'^\s*\*\*Extract Key Information.*?\*\*.*?(?=\n\n\*\*|$)', '', cleaned, flags=re.MULTILINE | re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r'^\s*\*\*Draft Summary.*?\*\*.*?(?=\n\n\*\*|$)', '', cleaned, flags=re.MULTILINE | re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r'^\s*\*\*Check Constraints.*?\*\*.*?(?=\n\n\*\*|$)', '', cleaned, flags=re.MULTILINE | re.IGNORECASE | re.DOTALL)

        # Remove bullet point lists that are part of LLM's internal analysis
        cleaned = re.sub(r'^\s*-\s*\*\*.*?\*\*:.*?(?=\n\n|$)', '', cleaned, flags=re.MULTILINE | re.DOTALL)
        cleaned = re.sub(r'^\s*-\s*[^\n]+\n(?=\s*-\s*[^\n]+\n)', '', cleaned, flags=re.MULTILINE | re.DOTALL)

        # Remove self-correction/verification notes
        cleaned = re.sub(r'Self-Correction.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Verification during thought.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Double check constraints.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'One minor adjustment.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Revised.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Word count check.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Let\'s refine.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Final Check.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Output Generation.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Proceeds.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Ready.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Output matches response.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Note: I will ensure.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'All good.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Text to output.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'All constraints verified.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)

        # Remove word count analysis and sentence counting
        cleaned = re.sub(r'Word count is ~\d+.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Let\'s count:.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Let\'s count words:.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Let\'s count exactly:.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Check constraints:.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Check rule \d+:.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)

        # Remove any remaining markdown-style headers
        cleaned = re.sub(r'^\s*#+\s*.*?$', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'^\s*\*\*.*?\*\*.*?$', '', cleaned, flags=re.MULTILINE)

        # Remove bullet points with asterisks
        cleaned = re.sub(r'^\s*-\s*\*\*.*?\*\*:.*?(?=\n\n|$)', '', cleaned, flags=re.MULTILINE | re.DOTALL)
        cleaned = re.sub(r'^\s*-\s*[^\n]+\n(?=\s*-\s*[^\n]+\n)', '', cleaned, flags=re.MULTILINE | re.DOTALL)

        # Remove bullet points with asterisks in the middle
        cleaned = re.sub(r'^\s*-\s*\*\*.*?\*\*:.*?(?=\n\n|$)', '', cleaned, flags=re.MULTILINE | re.DOTALL)

        # Remove word count analysis sections
        cleaned = re.sub(r'Word count:.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Sentences:.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Matches all constraints.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)

        # Remove "Let's verify" and similar analysis sections
        cleaned = re.sub(r'Let\'s verify.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Let\'s count.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Let\'s adjust.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'Let\'s recount.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)

        # Remove any remaining bullet points
        cleaned = re.sub(r'^\s*-\s*[^\n]+\n', '', cleaned, flags=re.MULTILINE | re.DOTALL)

        # Remove duplicate summaries (when LLM provides both a detailed and concise version)
        # This only applies when we have multiple paragraphs that look like summaries
        paragraphs = [p.strip() for p in cleaned.split('\n\n') if p.strip()]

        # Only apply duplicate removal if we have multiple paragraphs AND they look like different versions of the same summary
        if len(paragraphs) > 1:
            # Check if paragraphs look like duplicate summaries (both contain similar content)
            summary_like_paragraphs = []
            for para in paragraphs:
                # A paragraph that looks like a summary should be reasonably long
                if len(para.split()) > 30:
                    summary_like_paragraphs.append(para)

            # If we have multiple summary-like paragraphs, check for duplicates
            if len(summary_like_paragraphs) > 1:
                # Keep the first one and remove subsequent duplicates
                first_summary = summary_like_paragraphs[0]
                # Check if the second summary is just a reworded version of the first
                second_summary = summary_like_paragraphs[1] if len(summary_like_paragraphs) > 1 else ""

                # Simple heuristic: if both summaries mention the same key entities and dates
                # and have similar structure, they're likely duplicates
                first_has_bse = 'BSE' in first_summary
                second_has_bse = 'BSE' in second_summary
                first_has_dates = any(re.search(r'\b(?:August|2026|11|13|14|17)\b', first_summary) for _ in range(3))
                second_has_dates = any(re.search(r'\b(?:August|2026|11|13|14|17)\b', second_summary) for _ in range(3))

                if first_has_bse and second_has_bse and first_has_dates and second_has_dates:
                    # These are likely duplicate summaries, keep only the first
                    cleaned = first_summary
                else:
                    # These are different paragraphs, keep them all
                    cleaned = '\n\n'.join(paragraphs)
            else:
                # Not enough summary-like paragraphs to worry about duplicates
                cleaned = '\n\n'.join(paragraphs)
        else:
            # Only one paragraph, no need for duplicate removal
            cleaned = '\n\n'.join(paragraphs)

        # Clean up multiple newlines
        cleaned = re.sub(r'\n\s*\n', '\n\n', cleaned)

        result = cleaned.strip()
        logger.debug(f"[DocumentSummarizer] _clean_response output length: {len(result)} chars")
        logger.debug(f"[DocumentSummarizer] _clean_response output tail: {result[-200:]}")
        return result

    def _check_grounding(self, summary: str, source_text: str) -> float:
        """Rough lexical-overlap check: what fraction of the summary's distinctive words
        (4+ letters/digits) also appear somewhere in the source text.

        This is NOT semantic verification — it only catches gross mismatches (e.g. the summary
        talks about a different document, or the model went off-script). It will NOT catch a
        subtly wrong date or a plausible-sounding but invented detail. Treat a low score as
        "worth a human look", not as proof of hallucination, and treat a high score as
        "no obvious red flag", not as proof of correctness.
        """
        summary_tokens = set(re.findall(r'[a-z0-9]{4,}', summary.lower()))
        source_tokens = set(re.findall(r'[a-z0-9]{4,}', source_text.lower()))
        if not summary_tokens:
            return 0.0
        return len(summary_tokens & source_tokens) / len(summary_tokens)

    def _check_numeric_fidelity(self, summary: str, source_text: str) -> Dict[str, Any]:
        """Flag any number/date/amount/percentage in the summary that doesn't appear verbatim
        anywhere in the source text. For compliance documents, exact figures (share counts,
        record dates, circular numbers) matter far more than general phrasing, so this exact-match
        check is a much sharper hallucination signal than word-overlap for THIS domain.

        Caveat: pure text matching won't catch a reformatted number (e.g. "17,480,782" vs
        "17480782" would currently be flagged as unsupported since the format differs) - normalize
        further if you see false positives from formatting differences alone.
        """
        summary_numbers = set(_NUMERIC_PATTERN.findall(summary))
        source_numbers = set(_NUMERIC_PATTERN.findall(source_text))
        unsupported = sorted(n for n in summary_numbers if n not in source_numbers)
        return {"unsupported_numbers": unsupported}

    def _extract_metadata(self, text: str, document_type: str = "circular", response: str = None) -> Dict[str, Any]:
        """
        Extract metadata from text.
        
        Args:
            text: The document text to extract metadata from.
            document_type: "circular" or "inspection".
            response: Optional pre-generated response to use instead of calling LLM.
                     Useful for testing JSON extraction logic.
        """
        if response is None:
            # Call LLM to generate response
            if document_type == "inspection":
                prompt_val = INSPECTION_METADATA_PROMPT.format(text=text)
            else:
                prompt_val = METADATA_EXTRACTION_PROMPT.format(text=text)

            try:
                logger.info(
                    f"[DocumentSummarizer] Extracting metadata (type={document_type}) from document..."
                )
                response = self._client.invoke(prompt_val)

                if response.startswith("Failed to generate answer"):
                    logger.warning("[DocumentSummarizer] LLM failed to generate metadata.")
                    return self._empty_result()
            except Exception as e:
                logger.error(f"[DocumentSummarizer] Error calling LLM: {e}")
                return self._empty_result()
        
        # Process the response (either from LLM or provided)
        try:
            # Clean the response to remove any contamination before JSON extraction
            response = self._strip_think_tags(response)
            # Apply comprehensive cleaning to remove contamination that might interfere with JSON parsing
            response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL | re.IGNORECASE)
            response = re.sub(r'Here\'s a thinking process:.*?(?=\n\n)', '', response, flags=re.DOTALL | re.IGNORECASE)

            # Remove any remaining markdown-style headers that might interfere
            response = re.sub(r'^\s*#+\s*.*?$', '', response, flags=re.MULTILINE)
            response = re.sub(r'^\s*\*\*.*?\*\*.*?$', '', response, flags=re.MULTILINE)

            # Remove bullet points and numbered sections
            response = re.sub(r'^\s*[0-9]+\.\s.*?(?=\n\n|$)', '', response, flags=re.MULTILINE | re.DOTALL)
            response = re.sub(r'^\s*-\s*[^\n]+\n', '', response, flags=re.MULTILINE | re.DOTALL)

            # Remove conversational text and explanations
            response = re.sub(r'Here is.*?:\s*', '', response, flags=re.DOTALL | re.IGNORECASE)
            response = re.sub(r'I will.*?:\s*', '', response, flags=re.DOTALL | re.IGNORECASE)
            response = re.sub(r'The following.*?:\s*', '', response, flags=re.DOTALL | re.IGNORECASE)

            # Try to extract JSON using the fallback method first, as it's more robust
            data = self._extract_json_fallback(response)
            if data is not None:
                # Successfully extracted JSON
                pass
            else:
                # If fallback fails, try the original method for {{...}} format
                # Look for the pattern more carefully - the JSON should be between {{ and }}
                # First, try to find content between {{ and }}
                match = re.search(r'\{\{(.*?)\}\}', response, re.DOTALL)
                if match:
                    json_str = match.group(1).strip()
                    try:
                        data = json.loads(json_str)
                    except json.JSONDecodeError as e:
                        logger.error(f"[DocumentSummarizer] JSON decode failed for {{...}} pattern: {e}")
                        return self._empty_result()
                else:
                    logger.error("[DocumentSummarizer] No JSON found in metadata response.")
                    return self._empty_result()

            if document_type == "inspection":
                # Map inspection-specific fields; leave circular-only fields empty
                kw = data.get("keywords", [])
                ne = data.get("named_entities", [])
                return {
                    "violation_type": str(data.get("violation_type", ""))[:1000],
                    "keywords": (", ".join([str(k) for k in kw]) if isinstance(kw, list) else str(kw))[:2000],
                    "named_entities": (", ".join([str(e) for e in ne]) if isinstance(ne, list) else str(ne))[:2000],
                    "authority": "",
                    "department": "",
                    "published_date": "",
                    "circular_no": "",
                    "case_id": str(data.get("case_id", ""))[:255],
                    "stage": str(data.get("stage", ""))[:255],
                    "status": "",
                }

            # Circular path (original)
            return {
                "violation_type": str(data.get("violation_type", ""))[:1000],
                "keywords": (", ".join([str(k) for k in data.get("keywords")]) if isinstance(data.get("keywords"), list) else str(data.get("keywords", "")))[:2000],
                "named_entities": (", ".join([str(e) for e in data.get("named_entities")]) if isinstance(data.get("named_entities"), list) else str(data.get("named_entities", "")))[:2000],
                "authority": str(data.get("authority", ""))[:255],
                "department": str(data.get("department", ""))[:255],
                "published_date": str(data.get("published_date", "")),
                "circular_no": str(data.get("circular_no", ""))[:255],
                "case_id": str(data.get("case_id", ""))[:255],
                "stage": str(data.get("stage", ""))[:255],
                "status": str(data.get("status", ""))[:255],
            }
        except json.JSONDecodeError as e:
            logger.error(f"[DocumentSummarizer] Metadata JSON decode failed: {e}.")
            return self._empty_result()
        except Exception as e:
            logger.error(f"[DocumentSummarizer] Error generating metadata: {e}")
            return self._empty_result()

    def _generate_final_summary(self, text: str, document_type: str = "circular") -> str:
        if document_type == "inspection":
            prompt_val = INSPECTION_SUMMARY_PROMPT.format(text=text)
            min_words = self.MIN_SUMMARY_WORDS_INSPECTION
        else:
            prompt_val = FINAL_SUMMARY_PROMPT.format(text=text)
            min_words = self.MIN_SUMMARY_WORDS

        try:
            logger.info(
                f"[DocumentSummarizer] Generating final summary (type={document_type})..."
            )
            response = self._client.invoke(prompt_val)
            logger.debug(f"[DocumentSummarizer] Raw LLM response length: {len(response)} chars")
            logger.debug(f"[DocumentSummarizer] Raw LLM response preview (first 500 chars): {response[:500]}")
            logger.debug(f"[DocumentSummarizer] Raw LLM response tail (last 500 chars): {response[-500:]}")
            
            if response.startswith("Failed to generate answer"):
                logger.warning("[DocumentSummarizer] Final LLM failed to generate summary.")
                return text[:1000]  # Fallback to truncated text

            # Strip think tags first
            response_no_think = self._strip_think_tags(response)
            logger.debug(f"[DocumentSummarizer] After stripping think tags: {len(response_no_think)} chars")
            
            summary = self._clean_response(response_no_think)
            logger.debug(f"[DocumentSummarizer] After cleaning: {len(summary)} chars")
            logger.debug(f"[DocumentSummarizer] Summary preview (first 500 chars): {summary[:500]}")
            logger.debug(f"[DocumentSummarizer] Summary tail (last 500 chars): {summary[-500:]}")
            
            word_count = len(summary.split())
            source_word_count = len(text.split())

            # Only push the model for more detail when the source clearly *has* more to give.
            # If the source itself is a one-paragraph notice, forcing 150 words would mean
            # padding/repeating content, which is worse than an honest short summary.
            # For inspection rows the threshold is intentionally very low (MIN_SUMMARY_WORDS_INSPECTION)
            # so the retry never fires on tiny records.
            if word_count < min_words and source_word_count > min_words * 1.5:
                logger.info(
                    f"[DocumentSummarizer] Summary short ({word_count} words) relative to source "
                    f"({source_word_count} words) — retrying with an expansion prompt."
                )
                retry_prompt = prompt_val + (
                    "\n\nIMPORTANT: A previous attempt at this was too brief. Expand the summary using "
                    "more specific facts, names, dates, and figures that are explicitly present in the "
                    "document text above. Do not repeat sentences. Do not add anything not present in the "
                    "document."
                )
                try:
                    retry_response = self._client.invoke(retry_prompt)
                    if not retry_response.startswith("Failed to generate answer"):
                        retry_summary = self._clean_response(self._strip_think_tags(retry_response))
                        if len(retry_summary.split()) > word_count:
                            summary = retry_summary
                except Exception as e:
                    logger.error(f"[DocumentSummarizer] Retry for short summary failed: {e}")

            return summary
        except Exception as e:
            logger.error(f"[DocumentSummarizer] Error generating final summary: {e}")
            return text[:1000]

    def _map_reduce_text(self, text: str) -> str:
        # Dynamically size chunks to ~60% of the budget with 8% overlap
        chunk_size = int(self.budget_chars * 0.6)
        chunk_overlap = int(chunk_size * 0.08)
        
        chunker = Chunker(chunk_size=chunk_size, overlap=chunk_overlap)
        chunks_meta = chunker.chunk_document(text=text, metadata={})
        chunks = [c["content"] for c in chunks_meta]
        
        logger.info(f"[DocumentSummarizer] Map Step: Document split into {len(chunks)} chunks.")
        
        # Map step
        summaries = []
        skipped_count = 0
        for idx, chunk in enumerate(chunks):
            chunk_prompt = CHUNK_SUMMARY_PROMPT.format(text=chunk)
            try:
                resp = self._client.invoke(chunk_prompt)
                resp_text = self._clean_response(self._strip_think_tags(resp))
                if resp.startswith("Failed to generate answer") or not resp_text:
                    logger.info(f"[DocumentSummarizer] Chunk {idx+1}/{len(chunks)} failed or empty.")
                    skipped_count += 1
                elif "SKIPPED" in resp_text.upper():
                    logger.info(f"[DocumentSummarizer] Chunk {idx+1}/{len(chunks)} intentionally skipped (boilerplate/irrelevant).")
                    skipped_count += 1
                else:
                    summaries.append(resp_text)
                    logger.info(f"[DocumentSummarizer] Mapped chunk {idx+1}/{len(chunks)} (Length: {len(resp_text)})")
            except Exception as e:
                logger.error(f"[DocumentSummarizer] Error mapping chunk {idx+1}: {e}")
                skipped_count += 1

        logger.info(f"[DocumentSummarizer] Map step completed. {len(summaries)} chunks summarized, {skipped_count} skipped.")

        # Reduce step
        passes = 0
        while True:
            combined_len = sum(len(s) for s in summaries) + (len(summaries) * 5)
            if combined_len <= self.budget_chars or len(summaries) <= 1:
                logger.info(f"[DocumentSummarizer] Reduce complete. Final condensed length: {combined_len} chars.")
                return "\n\n".join(summaries)
            
            if passes >= self.MAX_REDUCE_PASSES:
                logger.warning(f"[DocumentSummarizer] MAX_REDUCE_PASSES ({self.MAX_REDUCE_PASSES}) exceeded. Truncating condensed summary to {self.budget_chars} chars.")
                return "\n\n".join(summaries)[:self.budget_chars]
                
            passes += 1
            logger.info(f"[DocumentSummarizer] Reduce Pass {passes}: Combining {len(summaries)} pieces.")
            
            new_summaries = []
            current_batch = []
            current_batch_len = 0
            
            for s in summaries:
                if current_batch_len + len(s) + 5 > chunk_size and current_batch:
                    batch_text = "\n\n".join(current_batch)
                    new_summaries.append(self._reduce_batch(batch_text))
                    current_batch = [s]
                    current_batch_len = len(s)
                else:
                    current_batch.append(s)
                    current_batch_len += len(s) + 5
                    
            if current_batch:
                batch_text = "\n\n".join(current_batch)
                new_summaries.append(self._reduce_batch(batch_text))
                
            summaries = new_summaries
            logger.info(f"[DocumentSummarizer] Reduce Pass {passes} complete: Output {len(summaries)} combined pieces.")

    def _reduce_batch(self, batch_text: str) -> str:
        prompt = (
            "Combine the following summaries into a single comprehensive, detailed summary paragraph of "
            "AT LEAST 5 sentences. Ensure you thoroughly cover the main purpose, key changes, dates, entities, "
            "and compliance actions in paragraph format. Deduplicate information where necessary. "
            "Do NOT begin with meta-commentary like 'Here is a combined summary' - start directly with the content.\n\n"
            f"Text:\n{batch_text}"
        )
        try:
            resp = self._client.invoke(prompt)
            if not resp.startswith("Failed to generate answer"):
                return self._clean_response(self._strip_think_tags(resp))
        except Exception as e:
            logger.error(f"[DocumentSummarizer] Error reducing batch: {e}")
        return batch_text

    def _extract_json_fallback(self, text: str) -> Dict[str, Any]:
        """
        Fallback method to extract JSON from contaminated LLM responses.
        Tries various strategies to find valid JSON.
        """
        # Try to find content between {{ and }} first (double curly braces)
        match = re.search(r'\{\{(.*?)\}\}', text, re.DOTALL)
        if match:
            json_str = match.group(1).strip()
            logger.debug(f"[DocumentSummarizer] Found {{...}} match: {repr(json_str[:100])}")
            # The content between {{ and }} might be missing the outer braces
            # If it doesn't start with {, wrap it in braces
            if not json_str.startswith('{'):
                json_str = '{' + json_str + '}'
            try:
                data = json.loads(json_str)
                if isinstance(data, dict) and any(key in data for key in ['violation_type', 'keywords', 'named_entities']):
                    return data
            except json.JSONDecodeError as e:
                logger.debug(f"[DocumentSummarizer] JSON decode error for {{...}}: {e}")
                pass

        # Try to find content between single { and } that looks like valid JSON
        # This handles cases where the JSON is wrapped in {{...}} but we need to extract the inner JSON
        # Look for patterns that start with {" and end with }
        json_matches = list(re.finditer(r'\{"[^"]*"\s*:\s*["\{\[]', text, re.DOTALL))
        if json_matches:
            # Try the last match first (often the LLM puts the final answer at the end)
            for match in reversed(json_matches):
                # Find the matching closing brace
                start = match.start()
                brace_count = 0
                end = start
                for i in range(start, len(text)):
                    if text[i] == '{':
                        brace_count += 1
                    elif text[i] == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            end = i + 1
                            break
                json_str = text[start:end]
                try:
                    data = json.loads(json_str)
                    if isinstance(data, dict) and any(key in data for key in ['violation_type', 'keywords', 'named_entities']):
                        return data
                except json.JSONDecodeError:
                    continue

        # Try to extract JSON by looking for the pattern after "OUTPUT JSON ONLY"
        output_json_match = re.search(r'OUTPUT JSON ONLY.*?(\{.*?\})', text, re.DOTALL | re.IGNORECASE)
        if output_json_match:
            try:
                data = json.loads(output_json_match.group(1))
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass

        # Try to extract JSON by looking for content between the last set of curly braces
        last_brace_match = re.search(r'\{(?:[^{}]|(?:\{(?:[^{}]|(?:\{[^{}]*\}))*\}))*\}', text, re.DOTALL)
        if last_brace_match:
            try:
                data = json.loads(last_brace_match.group(0))
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass

        return None

    def _empty_result(self, fallback_summary: str = "") -> Dict[str, Any]:
        return {
            "summary": fallback_summary,
            "violation_type": "",
            "keywords": "",
            "named_entities": "",
            "authority": "",
            "department": "",
            "published_date": "",
            "circular_no": "",
            "case_id": "",
            "stage": "",
            "status": ""
        }

_summarizer_instance = None

def get_document_summarizer() -> DocumentSummarizer:
    global _summarizer_instance
    if _summarizer_instance is None:
        _summarizer_instance = DocumentSummarizer()
    return _summarizer_instance