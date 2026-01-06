import asyncio
from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    Request,
)
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse

from .schemas import (
    IngestRequest,
    IngestResponse,
    IngestStatusResponse,
    MetadataResponse,
    MetadataTopicsResponse,
    QueryResponse,
)
from .services import ServerService, get_service


router = APIRouter()


@router.get("/health", tags=["operational"])
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post(
    "/metadata_ingest", response_model=IngestResponse, tags=["operational"]
)
async def metadata_ingest(
    req: IngestRequest,
    service: ServerService = Depends(get_service),
) -> IngestResponse:
    try:
        return await service.metadata_ingest(req)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=400, detail="config path wrong"
        ) from exc
    except (ValueError, ImportError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/sources_ingest", response_model=IngestResponse, tags=["operational"]
)
async def sources_ingest(
    req: IngestRequest,
    service: ServerService = Depends(get_service),
) -> IngestResponse:
    try:
        return await service.sources_ingest(req)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=400, detail="config path wrong"
        ) from exc
    except (ValueError, ImportError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/ingest/{job_id}/status",
    response_model=IngestStatusResponse,
    tags=["operational"],
)
async def ingest_status(
    job_id: str,
    service: ServerService = Depends(get_service),
) -> IngestStatusResponse:
    try:
        return await service.get_ingest_status(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/metadata/{topic}", response_model=MetadataResponse, tags=["operational"]
)
async def get_metadata(
    topic: str,
    service: ServerService = Depends(get_service),
) -> MetadataResponse:
    try:
        return await service.get_metadata(topic)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/get_topics", response_model=MetadataTopicsResponse, tags=["admin"]
)
async def list_topics(
    service: ServerService = Depends(get_service),
) -> MetadataTopicsResponse:
    try:
        return await asyncio.wait_for(service.list_metadata(), timeout=2.0)
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="topic list timed out (backend unavailable?)",
        ) from exc
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"topic list unavailable: {exc}"
        ) from exc


@router.delete("/metadata", tags=["admin"])
async def reset_metadata_all(
    service: ServerService = Depends(get_service),
) -> dict[str, str]:
    try:
        await asyncio.wait_for(service.reset_metadata_all(), timeout=2.0)
        return {"status": "ok", "scope": "all"}
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="reset metadata timed out (backend unavailable?)",
        ) from exc
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"reset failed: {exc}"
        ) from exc


@router.delete("/metadata/{topic}", tags=["admin"])
async def reset_metadata_topic(
    topic: str,
    service: ServerService = Depends(get_service),
) -> dict[str, str]:
    try:
        await asyncio.wait_for(service.reset_metadata_topic(topic), timeout=2.0)
        return {"status": "ok", "topic": topic}
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="reset metadata timed out (backend unavailable?)",
        ) from exc
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"reset failed: {exc}"
        ) from exc


@router.post("/query", response_model=QueryResponse, tags=["operational"])
async def query(
    query: str = Form(...),
    callback_url: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    service: ServerService = Depends(get_service),
) -> QueryResponse:
    return await service.query(
        query=query, callback_url=callback_url, image=image
    )


@router.delete("/admin/redis/reset", tags=["admin"])
async def reset_redis_backend(
    service: ServerService = Depends(get_service),
) -> dict[str, str]:
    try:
        await asyncio.wait_for(service.reset_redis_backend(), timeout=3.0)
        return {"status": "ok", "backend": "redis"}
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504, detail="redis reset timed out"
        ) from exc
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"redis reset failed: {exc}"
        ) from exc


@router.delete("/admin/qdrant/reset", tags=["admin"])
async def reset_qdrant_backend(
    service: ServerService = Depends(get_service),
) -> dict[str, object]:
    try:
        deleted = await asyncio.wait_for(
            service.reset_qdrant_backend(), timeout=5.0
        )
        return {
            "status": "ok",
            "backend": "qdrant",
            "deleted_collections": deleted,
        }
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504, detail="qdrant reset timed out"
        ) from exc
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"qdrant reset failed: {exc}"
        ) from exc


@router.delete("/admin/qdrant/collection/{collection_name}", tags=["admin"])
async def delete_qdrant_collection(
    collection_name: str,
    topic: str,
    service: ServerService = Depends(get_service),
) -> dict[str, object]:
    """
    Drop a specific Qdrant collection and clear per-source hashes for the given topic.
    Note: metadata hashes are left intact.
    """
    try:
        await asyncio.wait_for(
            service.delete_qdrant_collection(collection_name, topic), timeout=5.0
        )
        return {"status": "ok", "backend": "qdrant", "collection": collection_name, "topic": topic}
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504, detail="qdrant delete timed out"
        ) from exc
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"qdrant delete failed: {exc}"
        ) from exc


@router.get("/admin/qdrant/collections", tags=["admin"])
async def list_qdrant_collections(
    service: ServerService = Depends(get_service),
) -> dict[str, object]:
    try:
        collections = await asyncio.wait_for(
            service.list_qdrant_collections(), timeout=5.0
        )
        return {"status": "ok", "collections": collections}
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504, detail="qdrant list timed out"
        ) from exc
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"qdrant list failed: {exc}"
        ) from exc


def create_app() -> FastAPI:
    app = FastAPI(title="MCP Skeleton")

    @app.middleware("http")
    async def no_cache_docs(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path.rstrip("/") or "/"
        if path in ("/docs", "/openapi.json", "/redoc"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/openapi.json", include_in_schema=False)
    async def openapi_json() -> JSONResponse:
        # Regenerate schema on each request to avoid stale schemas.
        app.openapi_schema = None
        schema = get_openapi(
            title=app.title, version="0.1.0", routes=app.routes
        )
        return JSONResponse(schema)

    app.include_router(router, prefix="/api")
    return app


app = create_app()
