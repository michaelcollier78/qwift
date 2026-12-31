# Roadmap

Nothing here is checked off until it is merged to `main`. Items under review
are marked *(in review)*.

## Phase 0: Foundations
- [x] Repo skeleton, packaging, CI-less local test setup
- [x] Qwen2 / Qwen2.5 / Qwen3 `config.json` parsing and validation (#1)
- [x] Derived sizes: GQA group size, KV cache bytes per token (#1)

## Phase 1: Correct reference model
- [x] safetensors weight loading (single file and sharded index), name mapping (#3)
- [x] RMSNorm, rotary embeddings (incl. `rope_scaling` variants such as YaRN), GQA attention, SwiGLU MLP (#4)
- [x] Qwen3 per-head QK-norm (#4)
- [x] Reference forward pass; logits match `transformers` on small checkpoints (#5)
- [x] Greedy decode loop with a simple contiguous KV cache (#7)
- [x] Tokenizer integration (reuse `tokenizers`, no custom BPE) (#8)

## Phase 2: Serving basics
- [x] Sampling: temperature, top-k, top-p, repetition penalty, seeds (#9)
- [x] Paged KV cache (block table, allocator, prefix reuse) (#10)
- [x] Continuous batching scheduler (prefill/decode mixing, preemption) (#11)
- [x] Streaming generation API (#12)
- [ ] Sampling defaults from `generation_config.json`, text-level `generate_text()` *(in review)*

## Phase 3: Speed
- [ ] Profile the reference path, find the real bottlenecks
- [ ] Triton kernels: paged attention (decode), fused RMSNorm, fused RoPE
- [ ] CUDA graphs for decode
- [ ] Chunked prefill
- [ ] Speculative decoding (draft model, then n-gram / prompt lookup)

## Phase 4: Quantization
- [ ] int8 weight-only (per-channel)
- [ ] AWQ (4-bit) loading and dequant-matmul kernel
- [ ] GPTQ (4-bit) loading
- [ ] KV cache quantization (fp8 / int8)

## Phase 5: Mixture of experts
- [ ] Qwen2-MoE / Qwen3-MoE router (top-k, norm_topk_prob)
- [ ] Shared expert handling
- [ ] Grouped expert GEMM kernel
- [ ] Expert-parallel layout (single node)

## Phase 6: Serving and benchmarks
- [ ] OpenAI-compatible `/v1/chat/completions` and `/v1/completions`
- [ ] Benchmark harness: throughput and latency vs. Hugging Face `transformers`
- [ ] Benchmark vs. vLLM on the same hardware, with published methodology
- [ ] Multi-GPU tensor parallelism
