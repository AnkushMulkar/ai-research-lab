"""Stage 01: Local Inference VRAM & Bandwidth Estimator."""


def vram_gb(params_b: float, bits: float, context_len: int = 8192, layers: int = 32, kv_heads: int = 8, head_dim: int = 128) -> dict:
    weights = (params_b * 1e9 * (bits / 8)) / (1024 ** 3)
    kv_bytes = 2 * layers * kv_heads * head_dim * context_len * 2  # FP16 KV
    kv = kv_bytes / (1024 ** 3)
    return {"weights_gb": round(weights, 2), "kv_cache_gb": round(kv, 2), "total_gb": round(weights + kv, 2)}


if __name__ == "__main__":
    for label, b in [("FP16", 16.0), ("INT8", 8.0), ("Q4_K_M", 4.5)]:
        print(label, vram_gb(8.0, b))
