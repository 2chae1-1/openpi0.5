import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "4"

if hasattr(os, "sched_getaffinity"):
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, allowed[:4])

from pathlib import Path

import safetensors.torch
import torch

from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from prefix_inputs import prepare_prefix_inputs


@torch.inference_mode()
def main():
    torch.set_num_threads(4)

    meminfo = Path("/proc/meminfo").read_text().splitlines()
    available = int(next(
        line.split()[1]
        for line in meminfo
        if line.startswith("MemAvailable:")
    )) / 1024**2

    print(f"사용 가능한 RAM: {available:.1f} GiB", flush=True)
    if available < 32:
        raise RuntimeError("RAM 여유가 부족해서 중단했어.")

    config = Pi0Config(
        pi05=True,
        action_horizon=10,
        action_dim=32,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        dtype="bfloat16",
        pytorch_compile_mode=None,
    )

    print("π0.5를 CPU에 로드 중...", flush=True)
    model = PI0Pytorch(config)

    checkpoint = (
        "/data/intern01/checkpoints/"
        "pi05_libero_bf16/model.safetensors"
    )
    safetensors.torch.load_model(
        model, checkpoint, strict=True, device="cpu"
    )
    model.paligemma_with_expert.to_bfloat16_for_selected_params(
        "bfloat16"
    )
    model.float().eval()
    model.requires_grad_(False)

    # 실제 관측 전, 연결 검사용 입력
    torch.manual_seed(42)
    images = [
        torch.rand(1, 3, 224, 224) * 2 - 1,
        torch.rand(1, 3, 224, 224) * 2 - 1,
        torch.zeros(1, 3, 224, 224),
    ]
    image_masks = [
        torch.tensor([True]),
        torch.tensor([True]),
        torch.tensor([False]),
    ]

    # 실제 지시문이 아닌, 길이 처리 검사용 토큰
    lang_tokens = torch.tensor([
        [2, 10, 11, 12, 0, 0, 0, 0, 0, 0, 0, 0]
    ])
    lang_masks = torch.tensor([
        [True, True, True, True,
         False, False, False, False,
         False, False, False, False]
    ])

    print("기존 prefix 계산 중...", flush=True)
    original, original_pad, original_att = model.embed_prefix(
        images, image_masks, lang_tokens, lang_masks
    )

    (
        active_images,
        active_masks,
        trimmed_tokens,
        trimmed_masks,
        details,
    ) = prepare_prefix_inputs(
        images, image_masks, lang_tokens, lang_masks
    )

    print("입력을 정리한 prefix 계산 중...", flush=True)
    reduced, reduced_pad, reduced_att = model.embed_prefix(
        active_images,
        active_masks,
        trimmed_tokens,
        trimmed_masks,
    )

    assert tuple(original.shape) == (1, 780, 2048)
    assert tuple(reduced.shape) == (1, 516, 2048)
    assert reduced_pad.shape == reduced_att.shape == (1, 516)

    # 기존 출력에서 앞의 이미지 2개와 유효 언어만 꺼냄
    expected = torch.cat([
        original[:, :512],
        original[:, 768:772],
    ], dim=1)
    expected_pad = torch.cat([
        original_pad[:, :512],
        original_pad[:, 768:772],
    ], dim=1)
    expected_att = torch.cat([
        original_att[:, :512],
        original_att[:, 768:772],
    ], dim=1)

    torch.testing.assert_close(
        reduced, expected, atol=1e-5, rtol=1e-5
    )
    assert torch.equal(reduced_pad, expected_pad)
    assert torch.equal(reduced_att, expected_att)
    assert torch.isfinite(reduced).all().item()

    print("\n===== prefix 연결 결과 =====")
    print("기존 prefix:", tuple(original.shape))
    print("변경 prefix:", tuple(reduced.shape))
    print("카메라 위치:", details["kept_camera_indices"])
    print(
        "언어 길이:",
        details["language_length_before"],
        "→",
        details["language_length_after"],
    )
    print("남긴 임베딩·마스크 일치 검사: 통과")


if __name__ == "__main__":
    main()