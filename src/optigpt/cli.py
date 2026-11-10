"""CLI entrypoint for inspecting OptiGPT OpenVINO IR graphs and stage benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from optigpt.quantization import inspect_openvino_ir_xml, load_stage_benchmarks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="optigpt", description="OptiGPT Pruning & OpenVINO INT8 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ir = sub.add_parser("inspect-ir", help="Inspect OpenVINO IR XML FakeQuantize topology")
    p_ir.add_argument("--xml", default="configs/gpt2_pruned_openvino_ir/openvino_model.xml")

    p_rep = sub.add_parser("report", help="Print verified stage-by-stage optimization telemetry")
    p_rep.add_argument("--metrics", default="benchmarks/stage_metrics.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect-ir":
        res = inspect_openvino_ir_xml(Path(args.xml))
        print(json.dumps(res, indent=2))
        return 0
    if args.command == "report":
        data = load_stage_benchmarks(Path(args.metrics))
        for stage in data["stages"]:
            print(f"{stage['stage']:<32} | {stage['latency_ms_tok']:>6.2f} ms/tok | {stage['throughput_tok_s']:>5.2f} tok/s | PPL {stage['perplexity']:>5.2f}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
