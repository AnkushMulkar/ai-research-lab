# Frontier AI & Systems Study Notes (Stage 01 -> Stage 04)

1. **Quantization & Memory Math:** `FP16` (2 bytes/param) vs `FP8` (1 byte) vs `Q4` (~0.55 bytes) + KV-cache scaling.
2. **Distillation:** Logit-level KL-divergence + synthetic reasoning-trace distillation into 1.5B-8B student models.
3. **MoE & Long Context:** Sparse routing, Expert Parallelism (EP), RoPE/YaRN, Ring Attention.
4. **Post-Training & Agentic RL:** DPO, RLVR/GRPO, and sandboxed multi-turn tool-use rollouts.
5. **Clusters & Kernels:** Triton/CUDA kernels, Speculative Decoding, NVLink/InfiniBand, NCCL collectives.
