import os

# 반드시 JAX를 불러오기 전에 CPU 실행으로 설정
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "4"

# 공유 서버의 CPU 사용 범위 제한
if hasattr(os, "sched_getaffinity"):
    available = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, available[:4])

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

from openpi.models import siglip
from siglip_model import Pi05SigLIP


def load_jax_params(path):
    """추출 파일을 원본 Flax가 사용하는 중첩 딕셔너리로 복원."""
    params = {}

    with np.load(path, allow_pickle=False) as archive:
        for name in archive.files:
            parts = name.split("/")

            if parts[-1] != "value":
                raise ValueError(f"예상하지 못한 가중치 이름: {name}")

            parts = parts[:-1]
            current = params

            for part in parts[:-1]:
                current = current.setdefault(part, {})

            current[parts[-1]] = archive[name]

    return params


def main():
    torch.set_num_threads(4)

    if not torch.cuda.is_available():
        raise RuntimeError("GPU를 사용할 수 없어.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("사용할 GPU 한 대만 지정해 줘.")

    # FP32 비교에서 낮은 정밀도의 연산을 사용하지 않도록 설정
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    path = (
        Path.home() / "vla_lab/checkpoints/pi05_siglip_fp32.npz"
    )

    print("원본 코드:", siglip.__file__, flush=True)
    print("JAX 장치:", jax.devices(), flush=True)
    print("PyTorch GPU:", torch.cuda.get_device_name(0), flush=True)

    # 두 구현에 완전히 같은 입력 사용
    rng = np.random.default_rng(42)
    image = rng.uniform(
        -1, 1, size=(1, 224, 224, 3)
    ).astype(np.float32)

    print("원본 가중치를 CPU에 준비하는 중...", flush=True)
    params = load_jax_params(path)

    reference = siglip.Module(
        num_classes=2048,
        variant="So400m/14",
        pool_type="none",
        scan=True,
        dtype_mm="float32",
    )

    # 원본 구현을 그대로 호출하고 최종 토큰만 반환
    reference_forward = jax.jit(
        lambda p, x: reference.apply(
            {"params": p}, x, train=False
        )[0]
    )

    print(
        "원본 JAX 실행 중: 첫 실행에는 컴파일 시간이 필요해.",
        flush=True,
    )
    reference_output = np.asarray(
        reference_forward(params, jnp.asarray(image))
    )

    print("PyTorch 실행 중...", flush=True)
    model = Pi05SigLIP(path, torch.device("cuda:0")).eval()

    # JAX: [B, H, W, C] → PyTorch: [B, C, H, W]
    torch_image = (
        torch.from_numpy(image)
        .permute(0, 3, 1, 2)
        .contiguous()
        .to("cuda:0")
    )

    with torch.inference_mode():
        torch_output, _, _ = model(torch_image)
        torch_output = torch_output.cpu().numpy()

    assert reference_output.shape == torch_output.shape
    assert np.isfinite(reference_output).all()
    assert np.isfinite(torch_output).all()

    # 오차 집계는 float64로 계산
    ref = reference_output.astype(np.float64)
    actual = torch_output.astype(np.float64)
    diff = actual - ref

    max_error = np.abs(diff).max()
    mean_error = np.abs(diff).mean()
    relative_l2 = (
        np.linalg.norm(diff)
        / max(np.linalg.norm(ref), 1e-12)
    )

    print("\n===== 출력 비교 =====")
    print("원본 shape:", reference_output.shape)
    print("PyTorch shape:", torch_output.shape)
    print(f"최대 절대 오차: {max_error:.8e}")
    print(f"평균 절대 오차: {mean_error:.8e}")
    print(f"상대 L2 오차: {relative_l2:.8e}")

    # 첫 점검용 허용 오차. 성능 유지의 판정 기준은 아님.
    close = np.allclose(
        reference_output,
        torch_output,
        atol=1e-3,
        rtol=1e-3,
    )
    print("초기 허용 오차 검사:", "통과" if close else "차이 확인 필요")


if __name__ == "__main__":
    main()