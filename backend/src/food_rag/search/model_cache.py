"""Download the pinned public model files used by the retrieval pipeline."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from .embeddings import BGE_REVISION, BGE_WEIGHTS_FILE, BGE_WEIGHTS_REPO

E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def main() -> None:
    root = Path(__file__).resolve().parents[4]
    load_dotenv(root / ".env", override=False)
    work = root / "backend" / "retrieval"
    cache = Path(os.getenv("BGE_MODEL_CACHE") or work / "model_cache").expanduser().resolve()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    from huggingface_hub import snapshot_download

    models = (
        (
            "intfloat/multilingual-e5-small",
            E5_REVISION,
            ("*.json", "sentencepiece.bpe.model"),
            work / "model_cache",
        ),
        (BGE_WEIGHTS_REPO, BGE_REVISION, ("*.json", BGE_WEIGHTS_FILE), cache),
    )

    def download(spec):
        repo, revision, files, target = spec
        snapshot_download(
            repo,
            revision=revision,
            cache_dir=target,
            allow_patterns=files,
            token=False,
            max_workers=4,
        )
        print("Cached", repo, flush=True)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(download, models))


if __name__ == "__main__":
    main()
