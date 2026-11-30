from datetime import datetime
from pathlib import Path
import gc
import json
import statistics

import numpy as np
from PIL import Image
import torch

from siglip_model import Pi05SigLIP
from visionzip import compress_tokens


WARMUP = 10
REPEATS = 50


def measure(function):
    # 첫 실행의 초기화 영향을 줄이기 위한 준비 실행
    for _ in range(WARMUP):
        result = function()
        del result

    torch.cuda.synchronize()
    gc.collect()

    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    times = []

    for _ in range(REPEATS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        result = function()
        end.record()

        # GPU 계산이 끝난 뒤 시간을 읽음
        end.synchronize()
        times.append(start.elapsed_time(end))
        del result

    peak = torch.cuda.max_memory_allocated()

    return {
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "baseline_allocated_mib": baseline / 1024**2,
        "peak_allocated_mib": peak / 1024**2,
        "additional_peak_mib": (peak - baseline) / 1024**2,
        "samples_ms": times,
    }


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU를 사용할 수 없어.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("사용할 GPU 한 대만 지정해 줘.")

    device = torch.device("cuda:0")
    free_bytes, _ = torch.cuda.mem_get_info(device)

    print("사용 GPU:", torch.cuda.get_device_name(0), flush=True)
    print(f"GPU 여유: {free_bytes / 1024**3:.2f} GiB", flush=True)

    if free_bytes < 2.5 * 1024**3:
        raise RuntimeError("GPU 여유가 부족해서 중단했어.")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    root = Path.home() / "vla_lab"
    image_path = root / "data/libero_base_frame.png"
    weight_path = root / "checkpoints/pi05_siglip_fp32.npz"

    with Image.open(image_path) as source:
        image = source.convert("RGB").resize(
            (224, 224), Image.Resampling.BILINEAR
        )

    array = np.array(image, dtype=np.float32) / 127.5 - 1
    tensor = (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
        .to(device)
    )

    print("SigLIP 가중치 로드 중...", flush=True)
    model = Pi05SigLIP(weight_path, device).eval()

    def run_siglip():
        return model(tensor, capture_layer=-1)

    def run_combined():
        tokens, attention, key = run_siglip()
        compressed, _ = compress_tokens(
            tokens, attention, key,
            dominant_count=96,
            contextual_count=32,
        )
        return compressed

    # 원본과 결합 경로는 저장된 중간 출력 없이 각각 측정
    print("1/3 SigLIP 측정 중...", flush=True)
    siglip_result = measure(run_siglip)

    print("2/3 SigLIP + 압축 측정 중...", flush=True)
    combined_result = measure(run_combined)

    # 압축만 측정할 때는 SigLIP 출력을 미리 준비
    tokens, attention, key = run_siglip()
    torch.cuda.synchronize()

    def run_compression():
        return compress_tokens(
            tokens, attention, key,
            dominant_count=96,
            contextual_count=32,
        )

    print("3/3 압축만 측정 중...", flush=True)
    compression_result = measure(run_compression)

    results = {
        "settings": {
            "gpu": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "dtype": "float32",
            "image": str(image_path),
            "capture_layer": -1,
            "dominant_count": 96,
            "contextual_count": 32,
            "warmup": WARMUP,
            "repeats": REPEATS,
            "timing": "CUDA events",
            "note": (
                "SigLIP explicitly computes attention matrices. "
                "This is not a benchmark of the original OpenPI runtime."
            ),
        },
        "siglip": siglip_result,
        "siglip_plus_compression": combined_result,
        "compression_only": compression_result,
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = root / "runs" / f"benchmark_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    output_path = output_dir / "results.json"
    output_path.write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    print("\n===== 측정 결과 =====")
    for name, result in [
        ("SigLIP", siglip_result),
        ("압축만", compression_result),
        ("SigLIP + 압축", combined_result),
    ]:
        print(
            f"{name}: "
            f"평균 {result['mean_ms']:.3f} ms / "
            f"중앙값 {result['median_ms']:.3f} ms / "
            f"최대 할당 {result['peak_allocated_mib']:.1f} MiB / "
            f"기준 대비 추가 {result['additional_peak_mib']:.1f} MiB"
        )

    print("결과 저장:", output_path)


if __name__ == "__main__":
    main()