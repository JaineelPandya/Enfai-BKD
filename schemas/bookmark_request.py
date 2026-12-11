from pydantic import BaseModel

class BookmarkRequest(BaseModel):
    query_text: str
