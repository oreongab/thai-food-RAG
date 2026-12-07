"""Record the exact CPU Torch build installed in the container image."""

import json
from importlib.metadata import version
from pathlib import Path


manifest_path = Path("backend/retrieval/index_manifest.json")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
indexed_torch = manifest["packages"]["torch"]
runtime_torch = version("torch")

if indexed_torch.split("+", 1)[0] != runtime_torch.split("+", 1)[0]:
    raise RuntimeError(
        f"Torch runtime {runtime_torch} does not match indexed release {indexed_torch}"
    )
if "+cpu" not in runtime_torch:
    raise RuntimeError(f"Expected the CPU-only Torch wheel, got {runtime_torch}")

manifest["packages"]["torch"] = runtime_torch
manifest_path.write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
