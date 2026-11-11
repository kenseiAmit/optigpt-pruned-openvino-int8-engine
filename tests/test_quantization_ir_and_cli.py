from pathlib import Path
import json
import pytest
from optigpt.cli import main
from optigpt.quantization import inspect_openvino_ir_xml, load_stage_benchmarks


ROOT = Path(__file__).resolve().parents[1]


def test_inspect_openvino_ir_xml():
    info = inspect_openvino_ir_xml(ROOT / "configs/gpt2_pruned_openvino_ir/openvino_model.xml")
    assert info["int8_quantized"] is True
    assert info["fake_quantize_nodes"] == 73
    assert info["total_layers"] > 500


def test_inspect_missing_xml_raises():
    with pytest.raises(FileNotFoundError):
        inspect_openvino_ir_xml(ROOT / "configs/does_not_exist.xml")


def test_load_stage_benchmarks():
    data = load_stage_benchmarks(ROOT / "benchmarks/stage_metrics.json")
    assert len(data["stages"]) == 5
    assert data["ir_logit_cosine_similarity"] >= 0.999


def test_cli_commands(capsys):
    rc1 = main(["inspect-ir", "--xml", str(ROOT / "configs/gpt2_pruned_openvino_ir/openvino_model.xml")])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["fake_quantize_nodes"] == 73

    rc2 = main(["report", "--metrics", str(ROOT / "benchmarks/stage_metrics.json")])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "OpenVINO NNCF INT8 IR" in out2
