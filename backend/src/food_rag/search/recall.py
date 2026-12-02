"""Use a second cross encoder to find more relevant results below the first three."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path


POLICY = "grounded_bge_recall_v1"
WINDOW = 20
PROTECTED = 3
RANK_OFFSET = 10
BGE_WEIGHT = float(os.getenv("RETRIEVAL_BGE_RECALL_WEIGHT", "0.75"))
if not math.isfinite(BGE_WEIGHT) or BGE_WEIGHT < 0:
    raise ValueError("RETRIEVAL_BGE_RECALL_WEIGHT ต้องเป็นจำนวนจริงไม่ติดลบ")
MODEL_ID = "onnx-community/bge-reranker-v2-m3-ONNX"
REVISION = "a3046abee880d6e78833e4e885939754355156bd"
WEIGHTS_SHA256 = "912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d"
MAX_LENGTH = 512
BATCH_SIZE = 8
CPU_THREADS = 3


def model_config() -> dict:
    return {"model_id": MODEL_ID, "revision": REVISION, "weights_sha256": WEIGHTS_SHA256,
            "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "cpu_threads": CPU_THREADS,
            "window": WINDOW, "protected": PROTECTED, "rank_offset": RANK_OFFSET,
            "bge_weight": BGE_WEIGHT}


class BGEReranker:
    def __init__(self, cache_dir: Path):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        weights = Path(hf_hub_download(
            MODEL_ID, "onnx/model_quantized.onnx", revision=REVISION,
            cache_dir=cache_dir, local_files_only=True, token=False,
        ))
        digest = hashlib.sha256()
        with weights.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != WEIGHTS_SHA256:
            raise ValueError("BGE reranker weights differ from the pinned checksum")

        self.tokenizer = AutoTokenizer.from_pretrained(str(weights.parent.parent), local_files_only=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_THREADS
        self.session = ort.InferenceSession(str(weights), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {item.name for item in self.session.get_inputs()}

    def score(self, question: str, passages: list[str]) -> list[float]:
        scores = []
        for start in range(0, len(passages), BATCH_SIZE):
            batch = passages[start:start + BATCH_SIZE]
            tokens = self.tokenizer([question] * len(batch), batch, padding=True, truncation=True,
                                    max_length=MAX_LENGTH, return_tensors="np")
            outputs = self.session.run(None, {name: tokens[name] for name in self.input_names})
            scores.extend(map(float, outputs[0].reshape(-1)))
        if len(scores) != len(passages) or not all(map(math.isfinite, scores)):
            raise ValueError("BGE reranker returned invalid logits")
        return scores


def fuse_head(ranked: list[dict], bge_scores: list[float]) -> list[dict]:
    """Fuse ranks so that GTE and BGE logit scales need not match."""
    head = ranked[:WINDOW]
    if len(bge_scores) != len(head):
        raise ValueError("BGE scores must match the recipe order")
    bge_order = sorted(range(len(head)), key=lambda index: (-bge_scores[index], index))
    bge_rank = {index: rank for rank, index in enumerate(bge_order, 1)}
    rows = []
    for index, row in enumerate(head):
        grounded_rank = index + 1
        score = 1 / (RANK_OFFSET + grounded_rank) + BGE_WEIGHT / (RANK_OFFSET + bge_rank[index])
        rows.append({**row, "rank_before_recall": grounded_rank, "recall_bge_logit": bge_scores[index],
                     "recall_bge_rank": bge_rank[index], "recall_fusion_score": score})
    tail = sorted(rows[PROTECTED:], key=lambda row: (-row["recall_fusion_score"], row["rank_before_recall"]))
    return rows[:PROTECTED] + tail + ranked[WINDOW:]
