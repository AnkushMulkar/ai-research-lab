"""Stage 01 (2026-12-30): KV-Cache Memory Scaling (MHA vs GQA across 2K-128K context)."""


def kv_cache_gb(context_len: int, layers: int = 32, kv_heads: int = 8, head_dim: int = 128) -> float:
    bytes_total = 2 * layers * kv_heads * head_dim * context_len * 2  # FP16 K+V
    return round(bytes_total / (1024 ** 3), 3)


if __name__ == "__main__":
    for ctx in [2048, 8192, 32768, 131072]:
        print(f"ctx={ctx}: GQA(8kv)={kv_cache_gb(ctx, kv_heads=8)} GB | MHA(32kv)={kv_cache_gb(ctx, kv_heads=32)} GB")
