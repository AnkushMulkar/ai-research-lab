# Vertical Combinator — AI Foundational Model & Systems Research Lab

Open-source notebooks, benchmarks, and reproducible systems experiments from **Vertical Combinator** (`https://www.verticalcombinator.com/research`).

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
1. Fork this repository and open a reproducible experiment folder (`experiments/<stage>-<topic>/`).
2. Include exact hardware specs, benchmark numbers, and reproduction commands.
3. Submit a PR or apply via `https://www.verticalcombinator.com/research#contribute`.
