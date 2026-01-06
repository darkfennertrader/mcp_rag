from typing import Optional
from uuid import uuid4

from fastapi import UploadFile

from .schemas import QueryResponse


class QueryService:
    async def query(
        self,
        query: str,
        callback_url: Optional[str] = None,
        image: Optional[UploadFile] = None,
    ) -> QueryResponse:
        _ = (callback_url, image)  # placeholder for future logic
        return QueryResponse(job_id=f"query-{uuid4().hex}")
