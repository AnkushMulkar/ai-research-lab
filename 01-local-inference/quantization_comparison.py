"""Stage 01 (2026-12-29): Open-Weight Quantization Footprint Comparison."""


def model_footprint_gb(params_b: float, bits: float) -> float:
    return round((params_b * 1e9 * (bits / 8)) / (1024 ** 3), 2)


if __name__ == "__main__":
    quants = [("FP16", 16.0), ("INT8", 8.0), ("Q4_K_M", 4.5), ("Q2_K", 2.6)]
    for size in [3.0, 8.0, 70.0]:
        row = {name: f"{model_footprint_gb(size, b)} GB" for name, b in quants}
        print(f"{int(size)}B:", row)
