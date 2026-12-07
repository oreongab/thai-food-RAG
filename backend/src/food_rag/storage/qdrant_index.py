"""Connect to the dense collection declared in the index manifest."""

from __future__ import annotations

import os
from urllib.parse import urlsplit


def validate_qdrant_url(
    url: str,
    *,
    free_cloud_confirmed: bool = False,
    allowed_hosts: str | None = None,
) -> str:
    """Allow loopback Qdrant or an HTTPS endpoint after explicit free-tier confirmation."""
    parsed = urlsplit(url.strip())
    has_credentials = parsed.username is not None or parsed.password is not None
    has_suffix = bool(parsed.query or parsed.fragment or parsed.path not in {"", "/"})
    is_loopback = (
        parsed.scheme == "http"
        and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        and not has_credentials
        and not has_suffix
    )
    if is_loopback:
        return url.rstrip("/")

    hosts_env = allowed_hosts if allowed_hosts is not None else os.getenv("QDRANT_ALLOWED_HOSTS", "")
    allowlist = {host.strip().casefold() for host in hosts_env.split(",") if host.strip()}
    host_allowed = not allowlist or (parsed.hostname or "").casefold() in allowlist
    is_https_cloud = (
        parsed.scheme == "https"
        and bool(parsed.hostname)
        and parsed.port in {None, 443}
        and not has_credentials
        and not has_suffix
        and host_allowed
    )
    if is_https_cloud and free_cloud_confirmed:
        return url.rstrip("/")
    if is_https_cloud:
        raise ValueError(
            "Qdrant Cloud ถูกปิดไว้จนกว่าจะตรวจใน Console ว่า cluster เป็น Free Tier "
            "แล้วตั้ง QDRANT_CLOUD_FREE_CONFIRMED=true"
        )
    raise ValueError(
        "อนุญาตเฉพาะ Qdrant local loopback หรือ HTTPS endpoint ที่ตั้งค่า QDRANT_ALLOWED_HOSTS "
        "และยืนยัน Free Tier แล้ว เพื่อคุมขอบเขตค่าใช้จ่าย"
    )


def connect(index_metadata: dict, dimension: int, point_count: int):
    """Validate that the selected collection belongs to the prepared corpus."""
    from qdrant_client import QdrantClient, models

    collection = index_metadata["collection_name"]
    qdrant_url = validate_qdrant_url(
        os.getenv("QDRANT_URL", "http://127.0.0.1:6333"),
        free_cloud_confirmed=os.getenv("QDRANT_CLOUD_FREE_CONFIRMED", "").strip().lower() == "true",
    )
    if qdrant_url != index_metadata.get("qdrant_url"):
        raise RuntimeError(
            "QDRANT_URL ไม่ตรงกับ endpoint ที่สร้าง index; ใช้ endpoint เดิมหรือสร้าง index ใหม่"
        )
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip() if qdrant_url.startswith("https://") else None
    if qdrant_url.startswith("https://") and not qdrant_api_key:
        raise ValueError("ใส่ QDRANT_API_KEY ใน .env สำหรับ cluster ที่ยืนยันว่าเป็น Free Tier; ไม่แสดงค่า key")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=60)
    try:
        if not client.collection_exists(collection):
            raise RuntimeError("ไม่พบ collection ตาม manifest; ตรวจ endpoint/key หรือรัน 02 ใหม่")
        vector_config = client.get_collection(collection).config.params.vectors
        if (
            not isinstance(vector_config, models.VectorParams)
            or vector_config.size != dimension
            or vector_config.distance != models.Distance.COSINE
        ):
            raise ValueError("collection ที่ใช้ค้นต้องเป็นเวกเตอร์ BGE-M3 1,024 มิติ แบบ Cosine")
        if client.count(collection_name=collection, exact=True).count != point_count:
            raise ValueError("จำนวน Qdrant points ไม่ตรงกับ chunks ให้ตรวจการสร้างดัชนี")
    except Exception:
        client.close()
        raise
    return client
