import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "4"

if hasattr(os, "sched_getaffinity"):
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, allowed[:4])

from pathlib import Path

import numpy as np
import safetensors.torch
import torch

from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

from inspect_libero10_inputs import main as prepare_observation
from prefix_inputs import prepare_prefix_inputs


@torch.inference_mode()
def main():
    torch.set_num_threads(4)

    available_kib = next(
        int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    if available_kib / 1024**2 < 32:
        raise RuntimeError("사용 가능한 RAM이 32GiB 미만입니다.")

    data = prepare_observation()
    if data is None:
        raise RuntimeError("입력 검사 파일의 main()에 return data를 추가하세요.")

    names = list(data["image"])
    images = [
        torch.from_numpy(np.array(data["image"][name], copy=True))
        .permute(2, 0, 1).unsqueeze(0).float() / 255.0 * 2.0 - 1.0
        for name in names
    ]
    image_masks = [
        torch.tensor([bool(data["image_mask"][name])])
        for name in names
    ]
    tokens = torch.from_numpy(
        np.array(data["tokenized_prompt"], copy=True)
    ).long().unsqueeze(0)
    masks = torch.from_numpy(
        np.array(data["tokenized_prompt_mask"], copy=True)
    ).bool().unsqueeze(0)

    active_images, active_masks, short_tokens, short_masks, details = (
        prepare_prefix_inputs(images, image_masks, tokens, masks)
    )

    config = Pi0Config(
        pi05=True,
        discrete_state_input=True,
        action_horizon=10,
        action_dim=32,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        dtype="bfloat16",
        pytorch_compile_mode=None,
    )

    print("\nπ0.5 CPU FP32 로딩 중...", flush=True)
    model = PI0Pytorch(config)
    safetensors.torch.load_model(
        model,
        "/data/intern01/checkpoints/pi05_libero_bf16/model.safetensors",
        strict=True,
        device="cpu",
    )
    model.paligemma_with_expert.to_bfloat16_for_selected_params(
        "bfloat16"
    )
    model.float().eval()
    model.requires_grad_(False)

    print("원본 3카메라·언어 200슬롯 prefix 계산 중...", flush=True)
    original, original_pad, original_att = model.embed_prefix(
        images, image_masks, tokens, masks
    )

    print("실제 2카메라·뒤쪽 언어 패딩 제거 후 계산 중...", flush=True)
    reduced, reduced_pad, reduced_att = model.embed_prefix(
        active_images, active_masks, short_tokens, short_masks
    )

    # 원본 출력에서 정리 후에도 남아야 하는 위치를 선택
    image_tokens = 256
    language_start = len(images) * image_tokens
    language_end = details["language_length_after"]

    positions = [
        torch.arange(i * image_tokens, (i + 1) * image_tokens)
        for i in details["kept_camera_indices"]
    ]
    positions.append(
        torch.arange(language_start, language_start + language_end)
    )
    positions = torch.cat(positions)

    expected = original.index_select(1, positions)
    expected_pad = original_pad.index_select(1, positions)
    expected_att = original_att.index_select(1, positions)

    assert tuple(original.shape) == (1, 968, 2048)
    assert tuple(reduced.shape) == (1, 565, 2048)
    assert torch.isfinite(original).all().item()
    assert torch.isfinite(reduced).all().item()

    torch.testing.assert_close(
        reduced, expected, atol=1e-5, rtol=1e-5
    )
    assert torch.equal(reduced_pad, expected_pad)
    assert torch.equal(reduced_att, expected_att)

    print("\n===== 실제 관측 prefix 검사 =====")
    print("원본:", tuple(original.shape))
    print("정리 후:", tuple(reduced.shape))
    print("남긴 카메라:", [
        names[i] for i in details["kept_camera_indices"]
    ])
    print("임베딩 최대 절대 오차:",
          (reduced - expected).abs().max().item())
    print("남긴 임베딩·pad mask·attention mask 비교: PASS")


if __name__ == "__main__":
    main()