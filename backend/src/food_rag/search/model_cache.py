"""Download the pinned public model files used by the default retrieval pipeline."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

from dotenv import load_dotenv

from .embeddings import BGE_WEIGHTS_REPO, BGE_REVISION, BGE_WEIGHTS_FILE
from .recall import MODEL_ID as RECALL_ID, REVISION as RECALL_REVISION

GTE_ID = "Alibaba-NLP/gte-multilingual-reranker-base"
GTE_REVISION = "8215cf04918ba6f7b6a62bb44238ce2953d8831c"
GTE_CODE_REVISION = "d0284a3c6268d1484dd3b5398dfce7b32a51724e"
GTE_WEIGHTS_SHA256 = "10ebaa49322dd7e01a13a91c49810939e3f91f231aceaa47fdf0cab3083954f6"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def main():
    root = Path(__file__).resolve().parents[4]
    load_dotenv(root / ".env", override=False)
    work = root / "backend" / "retrieval"
    cache = Path(os.getenv("BGE_MODEL_CACHE") or work / "model_cache").expanduser().resolve()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    from huggingface_hub import snapshot_download

    models = (
        ("intfloat/multilingual-e5-small", E5_REVISION, ("*.json", "sentencepiece.bpe.model"), work / "model_cache"),
        (BGE_WEIGHTS_REPO, BGE_REVISION, ("*.json", BGE_WEIGHTS_FILE), cache),
        (GTE_ID, GTE_REVISION, ("*.json", "model.safetensors", "*.py", "sentencepiece.bpe.model"), cache),
        ("Alibaba-NLP/new-impl", GTE_CODE_REVISION, ("*.py", "config.json"), cache),
        (RECALL_ID, RECALL_REVISION, ("*.json", "onnx/model_quantized.onnx"), cache),
    )

    def download(spec):
        repo, revision, files, target = spec
        snapshot_download(repo, revision=revision, cache_dir=target,
                          allow_patterns=files, token=False, max_workers=4)
        print("Cached", repo, flush=True)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(download, models))


if __name__ == "__main__":
    main()
