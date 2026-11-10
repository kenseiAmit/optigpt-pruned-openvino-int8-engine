"""OpenVINO NNCF INT8 IR verification and Intel Neural Compressor PTQ helpers."""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET
from typing import Any, Dict


def inspect_openvino_ir_xml(xml_path: str | Path) -> Dict[str, Any]:
    """Inspect an OpenVINO IR .xml graph for FakeQuantize nodes, ops, and IR version."""
    path = Path(xml_path)
    if not path.exists():
        raise FileNotFoundError(f"OpenVINO IR XML not found: {path}")
    tree = ET.parse(path)
    root = tree.getroot()
    layers = root.findall(".//layer")
    op_counts: Dict[str, int] = {}
    for layer in layers:
        ltype = layer.attrib.get("type", "Unknown")
        op_counts[ltype] = op_counts.get(ltype, 0) + 1
    fq_count = op_counts.get("FakeQuantize", 0)
    return {
        "name": root.attrib.get("name", path.stem),
        "ir_version": root.attrib.get("version", "unknown"),
        "total_layers": len(layers),
        "fake_quantize_nodes": fq_count,
        "int8_quantized": fq_count > 0,
        "top_op_types": dict(sorted(op_counts.items(), key=lambda kv: kv[1], reverse=True)[:8]),
    }


def load_stage_benchmarks(metrics_path: str | Path) -> Dict[str, Any]:
    """Load verified stage-by-stage latency, perplexity, and memory telemetry."""
    return json.loads(Path(metrics_path).read_text(encoding="utf-8"))
