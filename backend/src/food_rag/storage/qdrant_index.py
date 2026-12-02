"""Connect to the dense collection declared in the index manifest."""

import os

from urllib.parse import urlsplit

QDRANT_FREE_CLOUD_URL = "https://e44de20c-0cd2-44e5-a893-f7a0f89383ec.australia-southeast1-0.gcp.cloud.qdrant.io"


def validate_qdrant_url(url: str, *, free_cloud_confirmed: bool = False) -> str:
    """Allow loopback Qdrant or the named cloud endpoint after a free-tier check."""
    parsed = urlsplit(url.strip())
    has_credentials = parsed.username is not None or parsed.password is not None
    has_suffix = bool(parsed.query or parsed.fragment or parsed.path not in {"", "/"})
    is_loopback = (
        parsed.scheme == "http"
        and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        and not has_credentials
        and not has_suffix
    )
    is_named_cloud = (
        url.rstrip("/") == QDRANT_FREE_CLOUD_URL
        and parsed.scheme == "https"
        and parsed.hostname == urlsplit(QDRANT_FREE_CLOUD_URL).hostname
        and parsed.port in {None, 443}
        and not has_credentials
        and not has_suffix
    )
    if is_loopback:
        return url.rstrip("/")
    if is_named_cloud and free_cloud_confirmed:
        return url.rstrip("/")
    if is_named_cloud:
        raise ValueError(
            "Qdrant Cloud ถูกปิดไว้จนกว่าจะตรวจใน Console ว่า cluster เป็น Free Tier "
            "แล้วตั้ง QDRANT_CLOUD_FREE_CONFIRMED=true"
        )
    raise ValueError(
        "อนุญาตเฉพาะ Qdrant local loopback หรือ Free Tier cluster endpoint "
        "ที่กำหนดไว้ในโปรเจกต์; ปฏิเสธ endpoint อื่นเพื่อคุมขอบเขตค่าใช้จ่าย"
    )


def connect(index_metadata, dimension, point_count):
    """Validate that the selected collection belongs to the prepared corpus."""
    collection = index_metadata["collection_name"]
    from qdrant_client import QdrantClient, models
    qdrant_url = validate_qdrant_url(
        os.getenv("QDRANT_URL", "http://127.0.0.1:6333"),
        free_cloud_confirmed=os.getenv("QDRANT_CLOUD_FREE_CONFIRMED", "").strip().lower() == "true",
    )
    if qdrant_url != index_metadata.get("qdrant_url"):
        raise RuntimeError("QDRANT_URL ไม่ตรงกับ endpoint ที่สร้าง index; ใช้ endpoint เดิมหรือสร้าง index ใหม่")
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip() if qdrant_url.startswith("https://") else None
    if qdrant_url.startswith("https://") and not qdrant_api_key:
        raise ValueError("ใส่ QDRANT_API_KEY ใน .env สำหรับ cluster ที่ยืนยันว่าเป็น Free Tier; ไม่แสดงค่า key")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=60)
    try:
        if not client.collection_exists(collection):
            raise RuntimeError("ไม่พบ collection ตาม manifest; ตรวจ endpoint/key หรือรัน 02 ใหม่")
        vector_config = client.get_collection(collection).config.params.vectors
        if (not isinstance(vector_config, models.VectorParams) or vector_config.size != dimension
                or vector_config.distance != models.Distance.COSINE):
            raise ValueError("collection ที่ใช้ค้นต้องเป็นเวกเตอร์ BGE-M3 1,024 มิติ แบบ Cosine")
        if client.count(collection_name=collection, exact=True).count != point_count:
            raise ValueError("จำนวน Qdrant points ไม่ตรงกับ chunks ให้ตรวจการสร้างดัชนี")
    except Exception:
        client.close()
        raise
    return client
