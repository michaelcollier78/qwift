# qwift

Fast inference for open-weight LLMs, with a focus on the Qwen family
(Qwen2.5, Qwen3, and the MoE variants).

> **Status: very early.** There is no usable inference path yet. Right now this
> repo is a plan and a few building blocks. Expect breaking changes, and
> don't expect speed numbers until there are benchmarks to back them up.

## Why

Most of the open-weight models people actually run are Llama-shaped
transformers with small variations. Qwen is close to that shape but has
enough quirks (QK-norm in Qwen3, sliding-window fields, large GQA ratios,
sparse MoE layers with shared experts) that a runtime tuned for it can skip
generality and spend the effort where it matters: memory traffic, KV cache
layout, and batching.

## Goals

- Load Qwen2/Qwen2.5/Qwen3 checkpoints straight from the Hugging Face layout
  (`config.json` + safetensors), no conversion step.
- A small, readable PyTorch reference implementation that is the source of
  truth for correctness tests.
- A fast path: paged KV cache, continuous batching, fused Triton kernels,
  quantized weights, speculative decoding.
- MoE support (Qwen2-MoE / Qwen3-MoE routing and expert dispatch).
- An OpenAI-compatible HTTP server and reproducible benchmarks against
  Hugging Face `transformers` and vLLM.

## Planned architecture

```
qwift/
  config.py      model config parsing and validation          (in progress)
  weights.py     safetensors loading, name mapping
  model/         reference PyTorch modules (RMSNorm, RoPE, GQA, SwiGLU, MoE)
  cache/         contiguous and paged KV cache
  sched/         request queue, continuous batching
  sampling.py    temperature / top-k / top-p / repetition penalty
  kernels/       Triton kernels (attention, RMSNorm, RoPE, dequant)
  quant/         int8, AWQ, GPTQ loaders
  server/        OpenAI-compatible API
bench/           comparison scripts
tests/
```

Layout will shift as things get built. See [docs/ROADMAP.md](docs/ROADMAP.md)
for the phased plan.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check .
```

Torch is an optional extra (`pip install -e ".[torch]"`); config parsing and
its tests don't need it.

## License

Apache-2.0. See [LICENSE](LICENSE).
