from typing import Iterable, Mapping

import httpx


async def ensure_collection(
    client: httpx.AsyncClient,
    base_url: str,
    collection: str,
    dense_vector_size: int,
    *,
    enable_sparse: bool = False,
    shard_number: int | None = None,
    sparse_on_disk: bool | None = None,
    hnsw_m: int | None = None,
    hnsw_ef_construct: int | None = None,
    segment_number: int | None = None,
) -> None:
    url = f"{base_url}/collections/{collection}"
    resp = await client.get(url)
    if resp.status_code == 200:
        try:
            payload = resp.json() or {}
            existing_vectors = payload.get("result", {}).get("config", {}).get("params", {}).get("vectors", {})
            existing_sparse = payload.get("result", {}).get("config", {}).get("params", {}).get("sparse_vectors")
            existing_size = None
            if isinstance(existing_vectors, dict):
                if "size" in existing_vectors:
                    existing_size = existing_vectors.get("size")
                elif "dense" in existing_vectors and isinstance(existing_vectors.get("dense"), dict):
                    existing_size = existing_vectors["dense"].get("size")
            needs_reset = False
            if existing_size is not None and int(existing_size) != int(dense_vector_size):
                needs_reset = True
            if enable_sparse and not existing_sparse:
                needs_reset = True
            if needs_reset:
                await delete_collection(client, base_url, collection)
            else:
                return
        except Exception:
            # If parsing fails, fall through to recreate to avoid silent dimension mismatches.
            await delete_collection(client, base_url, collection)
    vectors_payload = {"dense": {"size": dense_vector_size, "distance": "Cosine"}}
    payload = {"vectors": vectors_payload}
    hnsw_cfg: dict[str, int] = {}
    if hnsw_m is not None and hnsw_m > 0:
        hnsw_cfg["m"] = int(hnsw_m)
    if hnsw_ef_construct is not None and hnsw_ef_construct > 0:
        hnsw_cfg["ef_construct"] = int(hnsw_ef_construct)
    if hnsw_cfg:
        payload["hnsw_config"] = hnsw_cfg
    optimizers_config: dict[str, int] = {}
    if segment_number is not None and segment_number > 0:
        optimizers_config["default_segment_number"] = int(segment_number)
    if optimizers_config:
        payload["optimizers_config"] = optimizers_config
    if shard_number and shard_number > 0:
        payload["shard_number"] = int(shard_number)
    if enable_sparse:
        sparse_index_conf: dict[str, bool] = {}
        on_disk_value = True if sparse_on_disk is None else bool(sparse_on_disk)
        sparse_index_conf["on_disk"] = on_disk_value
        payload["sparse_vectors"] = {"sparse": {"index": sparse_index_conf}}
    resp = await client.put(url, json=payload)
    if resp.status_code == 409:
        return
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
            detail = (
                body.get("status", {}).get("error")
                or body.get("status", {}).get("message")
                or body.get("result", {}).get("error")
                or body.get("result")
                or detail
            )
        except Exception:
            pass
        raise RuntimeError(f"qdrant ensure_collection failed ({resp.status_code}): {detail}")


async def delete_collection(client: httpx.AsyncClient, base_url: str, collection: str) -> None:
    url = f"{base_url}/collections/{collection}"
    resp = await client.delete(url)
    if resp.status_code not in (200, 204, 404):
        resp.raise_for_status()


async def list_collections(client: httpx.AsyncClient, base_url: str) -> list[str]:
    url = f"{base_url}/collections"
    resp = await client.get(url)
    resp.raise_for_status()
    payload = resp.json() or {}
    return [c.get("name") for c in payload.get("result", {}).get("collections", []) if c.get("name")]


async def delete_points_by_source(client: httpx.AsyncClient, base_url: str, collection: str, source_id: str) -> None:
    url = f"{base_url}/collections/{collection}/points/delete"
    payload = {
        "filter": {
            "must": [
                {"key": "source_id", "match": {"value": source_id}},
            ]
        }
    }
    resp = await client.post(url, json=payload)
    resp.raise_for_status()


async def upsert_points(
    client: httpx.AsyncClient,
    base_url: str,
    collection: str,
    points: Iterable[Mapping],
) -> None:
    url = f"{base_url}/collections/{collection}/points"
    payload = {"points": list(points)}
    resp = await client.put(url, json=payload)
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
            detail = (
                body.get("status", {}).get("error")
                or body.get("status", {}).get("message")
                or body.get("result", {}).get("error")
                or body.get("result")
                or detail
            )
        except Exception:
            pass
        raise RuntimeError(f"qdrant upsert failed ({resp.status_code}): {detail}")
