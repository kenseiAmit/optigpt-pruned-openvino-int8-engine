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
