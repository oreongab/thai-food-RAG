"""Dense BGE-M3 embeddings and resumable vector files for the retrieval notebooks."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from filelock import FileLock
from tqdm.auto import tqdm

BGE_MODEL_ID = "BAAI/bge-m3"
BGE_WEIGHTS_REPO = "Xenova/bge-m3"
BGE_REVISION = "46ce10a0ac77ca4bab460d6676ba8260b33e68dc"
BGE_WEIGHTS_FILE = "onnx/model_quantized.onnx"
BGE_DIMENSION = 1024
BGE_MAX_TOKENS = 8192
BGE_SPEC = {
    "provider": "local",
    "model_id": BGE_MODEL_ID,
    "weights_repository": BGE_WEIGHTS_REPO,
    "weights_file": BGE_WEIGHTS_FILE,
    "revision": BGE_REVISION,
    "dimension": BGE_DIMENSION,
    "max_input_tokens": BGE_MAX_TOKENS,
    "pooling": "cls",
    "normalized": True,
    "runtime": "onnxruntime",
    "quantization": "8-bit",
}


def sha256_file(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class BGEEncoder:
    def __init__(self, cache_dir, *, local_only=False):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        cache_dir = Path(cache_dir).expanduser().resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        files = ("config.json", "tokenizer_config.json", "special_tokens_map.json",
                 "tokenizer.json", BGE_WEIGHTS_FILE)
        paths = {}
        for name in files:
            try:
                paths[name] = hf_hub_download(BGE_WEIGHTS_REPO, name, revision=BGE_REVISION,
                                              cache_dir=cache_dir, local_files_only=True)
            except FileNotFoundError:
                if local_only:
                    raise
                print(f"ดาวน์โหลด BGE-M3: {name}", flush=True)
                paths[name] = hf_hub_download(BGE_WEIGHTS_REPO, name, revision=BGE_REVISION,
                                              cache_dir=cache_dir)
        snapshot = Path(paths["config.json"]).parent
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True,
                                                       trust_remote_code=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.session = ort.InferenceSession(
            paths[BGE_WEIGHTS_FILE], sess_options=options, providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        print(f"โหลด {BGE_MODEL_ID} แล้ว (ONNX 8-bit, CPU)")

    def encode(self, texts):
        inputs = self.tokenizer(
            texts, padding=True, truncation=False, return_tensors="np",
            return_token_type_ids="token_type_ids" in self.input_names,
        )
        if inputs["input_ids"].shape[1] > BGE_MAX_TOKENS:
            raise ValueError(f"ข้อความยาวเกิน {BGE_MAX_TOKENS} tokens ของ BGE-M3")
        feed = {name: inputs[name].astype(np.int64, copy=False) for name in self.input_names}
        hidden, = self.session.run(["last_hidden_state"], feed)
        vectors = hidden[:, 0, :].astype(np.float32, copy=False)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)


def load_or_embed_vectors(path, texts, identity, make_encoder, *, batch_size, description):
    """Return (vectors, cache_hit, elapsed_ms), resuming only a matching checkpoint."""
    path = Path(path)
    meta_path = path.with_suffix(".json")
    shape = (len(texts), BGE_DIMENSION)
    if not texts or batch_size < 1:
        raise ValueError("ต้องมีข้อความและ batch size ต้องมากกว่า 0")
    identity = {**identity, "embedding": BGE_SPEC, "count": len(texts)}

    with FileLock(str(path.with_suffix(".lock")), timeout=0):
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if any(meta.get(key) != value for key, value in identity.items()):
                raise RuntimeError(f"checkpoint ไม่ตรงกับข้อมูลหรือโมเดล: {path.name}")
        elif path.exists():
            raise RuntimeError(f"ไม่พบ metadata ของเวกเตอร์ {path.name}")
        else:
            meta = {**identity, "status": "in_progress", "completed_count": 0}
            write_json(meta_path, meta)

        if meta["status"] == "complete":
            if meta["completed_count"] != len(texts) or sha256_file(path) != meta["vectors_sha256"]:
                raise RuntimeError(f"ไฟล์เวกเตอร์ที่บันทึกไว้เสียหาย: {path.name}")
            vectors = np.load(path, mmap_mode="r", allow_pickle=False)
            if vectors.shape != shape or vectors.dtype != np.float32:
                raise ValueError(f"shape หรือ dtype ไม่ถูกต้อง: {path.name}")
            return vectors, True, 0.0

        completed = meta["completed_count"]
        if meta["status"] != "in_progress" or not isinstance(completed, int) or not 0 <= completed <= len(texts):
            raise RuntimeError(f"checkpoint status/count ไม่ถูกต้อง: {path.name}")
        if completed == 0:
            vectors = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
        else:
            vectors = np.load(path, mmap_mode="r+", allow_pickle=False)
            if vectors.shape != shape or vectors.dtype != np.float32:
                raise ValueError(f"shape หรือ dtype ของ checkpoint ไม่ถูกต้อง: {path.name}")

        encoder = make_encoder() if completed < len(texts) else None
        started = time.perf_counter()
        with tqdm(total=len(texts), initial=completed, desc=description, unit="item") as progress:
            for start in range(completed, len(texts), batch_size):
                stop = min(start + batch_size, len(texts))
                batch = encoder.encode(texts[start:stop])
                if (batch.shape != (stop - start, BGE_DIMENSION) or not np.isfinite(batch).all()
                        or not np.allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-4)):
                    raise ValueError("BGE-M3 คืน shape, norm หรือค่าของเวกเตอร์ไม่ถูกต้อง")
                vectors[start:stop] = batch
                vectors.flush()
                meta["completed_count"] = stop
                write_json(meta_path, meta)
                progress.update(stop - start)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        del encoder, vectors
        meta.update(status="complete", vectors_sha256=sha256_file(path))
        write_json(meta_path, meta)
        return np.load(path, mmap_mode="r", allow_pickle=False), False, elapsed_ms
