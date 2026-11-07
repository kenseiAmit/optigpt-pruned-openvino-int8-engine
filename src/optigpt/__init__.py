"""OptiGPT: Structured attention-head pruning & OpenVINO INT8 causal LM engine."""

__version__ = "1.0.0"

from optigpt.loader import load_causal_lm, prepare_padding_tokens
from optigpt.pruning import compute_head_prune_plan, prune_attention_heads, count_parameters
from optigpt.profiler import compute_shifted_perplexity, benchmark_generation_latency
from optigpt.quantization import inspect_openvino_ir_xml

__all__ = [
    "__version__",
    "load_causal_lm",
    "prepare_padding_tokens",
    "compute_head_prune_plan",
    "prune_attention_heads",
    "count_parameters",
    "compute_shifted_perplexity",
    "benchmark_generation_latency",
    "inspect_openvino_ir_xml",
]
