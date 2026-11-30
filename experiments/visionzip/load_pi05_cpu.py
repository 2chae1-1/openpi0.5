import os

# 이번 프로세스는 CPU만 사용
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "4"

# 공유 서버의 CPU 사용 범위 제한
if hasattr(os, "sched_getaffinity"):
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, allowed[:4])

from pathlib import Path
from time import perf_counter

import safetensors.torch
import torch

from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch


def main():
    torch.set_num_threads(4)

    # 사용 가능한 시스템 RAM 확인
    lines = Path("/proc/meminfo").read_text().splitlines()
    available_kib = int(next(
        line.split()[1]
        for line in lines
        if line.startswith("MemAvailable:")
    ))
    available_gib = available_kib / 1024**2

    print(f"사용 가능한 RAM: {available_gib:.1f} GiB", flush=True)
    if available_gib < 32:
        raise RuntimeError("RAM 여유가 32GiB 미만이라 중단했어.")

    checkpoint = Path(
        "/data/intern01/checkpoints/pi05_libero_bf16/"
        "model.safetensors"
    )
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    config = Pi0Config(
        pi05=True,
        action_horizon=10,
        action_dim=32,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        dtype="bfloat16",
        pytorch_compile_mode=None,
    )

    start = perf_counter()

    print("CPU에 π0.5 모델 구조 생성 중...", flush=True)
    model = PI0Pytorch(config)

    print("기존 체크포인트 로드 중...", flush=True)
    safetensors.torch.load_model(
        model,
        str(checkpoint),
        strict=True,
        device="cpu",
    )

    # 기존 원본 로딩 함수와 같은 정밀도 변환 순서
    model.paligemma_with_expert.to_bfloat16_for_selected_params(
        "bfloat16"
    )
    model.float()
    model.eval()
    model.requires_grad_(False)

    parameters = list(model.parameters())
    devices = sorted({str(p.device) for p in parameters})
    dtypes = sorted({str(p.dtype) for p in parameters})
    count = sum(p.numel() for p in parameters)
    size = sum(p.numel() * p.element_size() for p in parameters)

    assert all(p.device.type == "cpu" for p in parameters)
    assert all(
        p.dtype == torch.float32
        for p in parameters
        if p.is_floating_point()
    )

    print("\n===== 모델 로딩 결과 =====")
    print("행동 출력 길이:", config.action_horizon)
    print("파라미터 수:", f"{count:,}")
    print("파라미터 장치:", devices)
    print("파라미터 정밀도:", dtypes)
    print(f"파라미터 용량: {size / 1024**3:.2f} GiB")
    print(f"구조 생성·로딩 시간: {perf_counter() - start:.1f}초")
    print("전체 모델 CPU 로딩: 성공")
    print("이번 검사는 여기서 종료하며 모델 메모리는 반환돼.")


if __name__ == "__main__":
    main()