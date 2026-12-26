"""Post-hoc absmean ternarization of the local MLX Qwen2.5 weights.

Writes one density row per linear layer and rule to results/qwen_density.jsonl, and exports
three matrices from a middle layer of the 1.5B model for timing on real-ish data.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ternkern import accounting, weights
from ternkern.native import REPO_ROOT
from ternkern.suites import QWEN_DIR, RESULTS, append_rows

log = logging.getLogger(__name__)

DENSITY_PATH = RESULTS / "qwen_density.jsonl"
EXPORT_MODEL = "qwen2.5-1.5b"
EXPORT_LAYER = 14
EXPORT_MODULES = ("self_attn.q_proj", "mlp.up_proj", "mlp.down_proj")


def density_row(stats: weights.TensorStats) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kind": "density",
        "model": stats.model,
        "module": stats.name,
        "layer_type": stats.kind,
        "rows": stats.rows,
        "cols": stats.cols,
        "rule": stats.rule,
        "zero_density": round(stats.zero_density, 6),
        "row_density_min": round(stats.row_density_min, 6),
        "row_density_max": round(stats.row_density_max, 6),
        "bitcos_bpw_symbols": round(accounting.bitcos_bpw_symbols(stats.zero_density), 6),
        "post_hoc_ternarized": True,
    }
    if stats.cols % accounting.QK == 0:
        for c in accounting.costs(stats.cols, stats.nnz_per_row):
            row[f"bpw_total_{c.format}"] = round(c.bpw_total, 6)
    return row


def run(models: tuple[str, ...] = tuple(weights.MLX_MODELS)) -> int:
    """Returns the number of density rows written; 0 when no model is cached."""
    rows: list[dict[str, Any]] = []
    index: list[dict[str, Any]] = []
    for model in models:
        snap = weights.model_dir(model)
        if snap is None:
            log.warning("%s is not in the Hugging Face cache; skipped", model)
            continue
        st = weights.SafeTensors(snap / "model.safetensors")
        bits, group = weights.quant_config(snap)
        for module in weights.linear_modules(st):
            w = weights.dequantize_mlx(st, module, bits, group)
            rules: list[tuple[str, int | None]] = [("tensor", None)]
            if w.shape[1] % accounting.QK == 0:
                rules.append(("block256", 256))
            for rule, block in rules:
                codes, scales = weights.absmean_ternarize(w, block)
                stats = weights.tensor_stats(model, module, codes, rule)
                rows.append(density_row(stats))
                layer = f"layers.{EXPORT_LAYER}."
                if (
                    model == EXPORT_MODEL
                    and rule == "tensor"
                    and layer in module
                    and module.endswith(EXPORT_MODULES)
                ):
                    label = f"qwen1.5b_L{EXPORT_LAYER}_{module.rsplit('.', 1)[-1]}"
                    path = QWEN_DIR / f"{label}.tern"
                    weights.write_matrix(path, codes, scales)
                    index.append(
                        {
                            "label": label,
                            "file": str(path.relative_to(REPO_ROOT)),
                            "rows": stats.rows,
                            "cols": stats.cols,
                            "zero_density": round(stats.zero_density, 4),
                        }
                    )
        log.info("%s: %d linear modules", model, len(weights.linear_modules(st)))
    if rows:
        DENSITY_PATH.unlink(missing_ok=True)
        append_rows(DENSITY_PATH, rows)
    if index:
        QWEN_DIR.mkdir(parents=True, exist_ok=True)
        (QWEN_DIR / "index.json").write_text(json.dumps(index, indent=2))
    return len(rows)


def exported_index(path: Path = QWEN_DIR / "index.json") -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data: list[dict[str, Any]] = json.loads(path.read_text())
    return data
