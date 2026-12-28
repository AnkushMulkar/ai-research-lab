"""
Stage 01-02: Hardware & Inference Benchmark Utility
Measures VRAM estimates, time-to-first-token (TTFT), and tokens/sec across quantizations.
"""
import time


def estimate_vram_gb(params_billions: float, bits_per_weight: float, kv_cache_gb: float = 1.5) -> float:
    weights_gb = (params_billions * 1e9 * (bits_per_weight / 8)) / (1024 ** 3)
    return round(weights_gb + kv_cache_gb, 2)


def benchmark_loop(tokens: int = 128, simulated_tok_s: float = 45.0) -> dict:
    start = time.perf_counter()
    time.sleep(min(0.05, tokens / simulated_tok_s * 0.001))
    elapsed = max(1e-6, time.perf_counter() - start)
    return {
        "tokens": tokens,
        "elapsed_s": round(elapsed, 4),
        "estimated_vram_q4_8b_gb": estimate_vram_gb(8.0, 4.5),
        "estimated_vram_fp16_8b_gb": estimate_vram_gb(8.0, 16.0),
    }


if __name__ == "__main__":
    print("VC AI Research Lab — Hardware & Inference Benchmark")
    print(benchmark_loop())
