# Vertical Combinator — AI Foundational Model & Systems Research Lab

Open-source notebooks, benchmarks, and reproducible systems experiments from **Vertical Combinator** (https://www.verticalcombinator.com/research).

> **Motive:** Move builders beyond wrapping external APIs into engineers who understand how foundational and open-weight models run, compress, distill, align, and scale on real market hardware.

---

## Beginner → Expert Research Journey

### Stage 01 · Beginner — Local Inference & Hardware Foundations
- **Target Hardware:** Laptop, Apple Silicon (Unified Memory), Single Consumer GPU
- **Core Concepts:**
  - Running open-weight models locally (`llama.cpp`, `MLX`, `Ollama`)
  - Quantization fundamentals (`FP16` → `INT8` → `Q4_K_M`, GGUF)
  - VRAM & memory-bandwidth math, KV-cache sizing, tokens/sec vs. TTFT benchmarking

### Stage 02 · Intermediate — High-Throughput Serving, Fine-Tuning & Distillation
- **Target Hardware:** `RTX 4090 / 5090`, `A10G`, `L40S`
- **Core Concepts:**
  - Production serving with **vLLM** & **SGLang** (continuous batching, PagedAttention)
  - Parameter-efficient fine-tuning (**LoRA / QLoRA**) & synthetic data curation
  - **Knowledge & Reasoning Distillation** (compressing large teacher models into 1.5B–8B students)
  - Quantization formats (**AWQ, GPTQ, FP8**) and automated regression evals

### Stage 03 · Advanced — Architectures, Long Context, MoE & Agentic RL
- **Target Hardware:** Multi-GPU `A100 / H100` Nodes
- **Core Concepts:**
  - Building Transformer, **Mixture of Experts (MoE)**, and **Hybrid SSM/Mamba** blocks from scratch in PyTorch (nano-scale 10M–150M params)
  - Long-context scaling (**RoPE / YaRN**, **Ring Attention / Context Parallelism**)
  - Multimodal & Omni tokenization (Vision-Language ViT + audio codecs)
  - Post-training & alignment: **DPO**, **RLVR / GRPO**, and **Agentic Environment RL** inside live code/terminal sandboxes
  - Custom **Triton / CUDA kernels** & **Speculative Decoding**

### Stage 04 · Expert — Distributed Training, Clusters & Frontier Safety
- **Target Hardware:** Multi-Node `H100 / H200 / B200` Clusters
- **Core Concepts:**
  - **4D/5D Parallelism** (`DP + FSDP + TP + PP + CP + EP`) & **FP8** mixed-precision training
  - Cluster networking (**NVLink / NVSwitch**, **InfiniBand / RoCEv2**, **NCCL collectives**)
  - **Prefill-Decode (PD) Disaggregation**, KV-cache offloading, and fault-tolerant checkpointing
  - Pre-training data pipelines (MinHash/LSH deduplication, quality filtering, mixing)
  - Frontier safety: contamination-free benchmarks, adversarial red-teaming, and refusal calibration

---

## How to Contribute
1. Fork this repository and add a reproducible experiment folder.
2. Include exact hardware specs, benchmark numbers, and reproduction commands.
3. Open a Pull Request directly on GitHub.

---

## Daily Activity Log

| Date | Stage | Machine / Hardware | Experiment / Script | Measured Result |
|---|---|---|---|---|
| 2026-12-28 | Stage 01 | Local | `01-local-inference/vram_estimator.py` | Initialized FP16/INT8/Q4 VRAM estimator |
| 2026-12-29 | Stage 01 | Local | `01-local-inference/quantization_comparison.py` | Compared FP16/INT8/Q4_K_M/Q2_K footprints across 3B/8B/70B |
| 2026-12-30 | Stage 01 | Local | `01-local-inference/kv_cache_scaling.py` | Benchmarked GQA vs MHA KV-cache growth from 2K to 128K context |
