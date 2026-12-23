<div align="center">

<img src="assets/hero-banner.svg" alt="OptiGPT Hero Banner" width="100%" />

<p>
  <a href="https://github.com/kenseiAmit/optigpt-pruned-openvino-int8-engine/actions/workflows/ci.yml">
    <img src="https://github.com/kenseiAmit/optigpt-pruned-openvino-int8-engine/actions/workflows/ci.yml/badge.svg" alt="CI Status" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/OpenVINO-2024.4%20NNCF%20INT8-0071C5" alt="OpenVINO INT8" />
  <img src="https://img.shields.io/badge/License-MIT-10B981" alt="MIT License" />
</p>

</div>

## Architecture Blueprint

![OptiGPT Architecture Blueprint](docs/images/architecture_blueprint.png)

## Overview

**OptiGPT** is an end-to-end causal language model compression and CPU deployment pipeline (`GPT-2 124M`) combining **20% uniform attention-head pruning**, **AMP fine-tuning perplexity recovery**, **Intel Neural Compressor static INT8 PTQ**, and **Intel NNCF OpenVINO INT8 IR export** (`73` `FakeQuantize` operations, `0.99995` FP32-to-INT8 logit cosine similarity).

## Verified Stage Telemetry

| Optimization Stage | Device | Median Latency | Throughput | WikiText-2 PPL | Memory / Artifact |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`FP16`) | CUDA T4 | `11.15 ms/tok` | `89.66 tok/s` | `39.75` | `268.9 MB` Peak VRAM |
| Pruned Pre-Finetune (`-20%` Heads) | CUDA T4 | `13.66 ms/tok` | `73.23 tok/s` | `639.63` | `263.4 MB` Peak VRAM |
| Pruned + Fine-Tuned (`3 Epochs`) | CUDA T4 | `13.66 ms/tok` | `73.23 tok/s` | **`44.24`** | `263.4 MB` Peak VRAM |
| INC Static INT8 PTQ | CPU | `29.44 ms/tok` | `33.97 tok/s` | `90.85` | `383.43 MB` ckpt |
| **OpenVINO NNCF INT8 IR** | **CPU** | **`26.78 ms/tok`** | **`37.34 tok/s`** | **`90.52`** | **`118.56 MB` IR (`73` FQ ops)** |

<p align="center">
  <img src="assets/live-demo.svg" alt="OptiGPT CLI Trace" width="92%" />
</p>

## Empirical Benchmark Charts

| Latency Comparison | Perplexity Recovery |
| :---: | :---: |
| ![Latency](docs/images/charts/latency_comparison.png) | ![Perplexity](docs/images/charts/perplexity_comparison.png) |
| **GPU Peak VRAM** | **CPU Peak RSS RAM** |
| ![GPU VRAM](docs/images/charts/memory_usage_gpu_vram.png) | ![CPU RAM](docs/images/charts/memory_usage_cpu_ram.png) |

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
optigpt inspect-ir
optigpt report
```


### Additional Empirical Telemetry

![5-Stage Pruning, Fine-Tuning & OpenVINO INT8 Scorecard](docs/images/charts/stage_tradeoff_scorecard.png)
