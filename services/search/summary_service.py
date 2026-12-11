class SummaryService:

    def __init__(self, max_chunks=5, max_chunk_length=1500):
        self.max_chunks = max_chunks
        self.max_chunk_length = max_chunk_length
        self._min_relevance_threshold = 0.55  # Minimum hybrid_score for inclusion

    def build_context(self, search_results):
        """
        Builds optimized context for the LLM with strict relevance filtering.
        
        Key improvements:
        1. Only include chunks with meaningful content (non-empty summary)
        2. Sort by hybrid_score to prioritize most relevant results
        3. Add document source isolation to prevent mixing chunks from different documents
        4. Filter by minimum relevance threshold to exclude low-quality matches
        5. Limit to 5 chunks for better precision
        
        Parameters
        ----------
        search_results : list

        Returns
        -------
        str
        """
        if not search_results:
            return "No relevant circulars found."

        # Sort by hybrid_score to prioritize most relevant results
        sorted_results = sorted(search_results, key=lambda x: x.get("hybrid_score", 0), reverse=True)
        
        # Filter out chunks with no meaningful content AND below relevance threshold
        meaningful_results = [
            item for item in sorted_results 
            if item.get("summary") 
            and len(item.get("summary", "").strip()) > 50  # Minimum 50 chars
            and item.get("hybrid_score", 0) >= self._min_relevance_threshold  # Relevance filter
        ]
        
        # Limit to max_chunks (default 5 for precision)
        top_chunks = meaningful_results[:self.max_chunks]
        
        if not top_chunks:
            return "No relevant circulars found."

        context = []

        for index, item in enumerate(top_chunks, start=1):
            title = item.get("title", "NA")
            department = item.get("department", "NA")
            category = item.get("category", "NA")
            circular_no = item.get("circular_no", "NA")
            published_date = item.get("published_date", "NA")
            url = item.get("url", item.get("document_url", "NA"))
            hybrid_score = item.get("hybrid_score", 0)
            semantic_score = item.get("semantic_score", 0)
            keyword_score = item.get("keyword_score", 0)
            content = item.get("content", "")
            
            # Add source isolation marker to prevent mixing chunks
            source_marker = f"SOURCE_DOCUMENT_{index}"

            if len(content) > self.max_chunk_length:
                content = content[: self.max_chunk_length] + "..."

            block = f"""
==========================================================
SOURCE_DOCUMENT_{index}
==========================================================

TITLE
{title}

DEPARTMENT
{department}

CATEGORY
{category}

CIRCULAR NUMBER
{circular_no}

PUBLISHED DATE
{published_date}

HYBRID SCORE
{hybrid_score:.4f}

SEMANTIC SCORE
{semantic_score:.4f}

KEYWORD SCORE
{keyword_score:.4f}

SOURCE
{url}

CONTENT
{content}

"""
            context.append(block)

        return "\n".join(context)
