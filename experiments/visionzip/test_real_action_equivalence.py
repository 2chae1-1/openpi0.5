import os

UUID = "GPU-4c59f2ca-aca6-62ba-c50a-b4e9c716ba96"
os.environ["CUDA_VISIBLE_DEVICES"] = UUID
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENPI_SKIP_MASKED_VIEWS"] = "0"

if hasattr(os, "sched_getaffinity"):
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, allowed[:4])

import json
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import safetensors.torch
import torch

from openpi.models.model import Observation
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

from inspect_libero10_inputs import main as prepare_observation
from prefix_inputs import prepare_prefix_inputs
from split_t400 import attach_split_sampler


def make_observation(data):
    return Observation.from_dict({
        "image": {
            name: torch.from_numpy(np.array(image, copy=True)).unsqueeze(0)
            for name, image in data["image"].items()
        },
        "image_mask": {
            name: torch.tensor([bool(mask)])
            for name, mask in data["image_mask"].items()
        },
        "state": torch.as_tensor(
            np.array(data["state"], copy=True), dtype=torch.float32
        ).unsqueeze(0),
        "tokenized_prompt": torch.as_tensor(
            np.array(data["tokenized_prompt"], copy=True),
            dtype=torch.long,
        ).unsqueeze(0),
        "tokenized_prompt_mask": torch.as_tensor(
            np.array(data["tokenized_prompt_mask"], copy=True),
            dtype=torch.bool,
        ).unsqueeze(0),
    })


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    available = next(
        int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    ) / 1024**2
    if available < 32:
        raise RuntimeError("사용 가능한 RAM이 32GiB 미만입니다.")

    data = prepare_observation()
    if data is None:
        raise RuntimeError("prepare_observation() needs return data")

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

    sampler = SimpleNamespace()
    attach_split_sampler(sampler, model)

    generator = torch.Generator(device="cpu").manual_seed(123)
    noise = torch.randn(
        (1, 10, 32), generator=generator, dtype=torch.float32
    )

    print("\n[1/2] 원본 입력 행동 생성 중...", flush=True)
    baseline = sampler._sample_actions(
        "cpu", make_observation(data),
        noise=noise.clone(), num_steps=10,
    )

    original_embed = model.embed_prefix
    trim_details = {}

    def trimmed_embed(self, images, masks, tokens, token_masks):
        images, masks, tokens, token_masks, details = (
            prepare_prefix_inputs(images, masks, tokens, token_masks)
        )
        trim_details.update(details)
        print("입력 정리:", details, flush=True)
        return original_embed(images, masks, tokens, token_masks)

    model.embed_prefix = MethodType(trimmed_embed, model)
    try:
        print("\n[2/2] 입력 정리 후 행동 생성 중...", flush=True)
        reduced = sampler._sample_actions(
            "cpu", make_observation(data),
            noise=noise.clone(), num_steps=10,
        )
    finally:
        model.embed_prefix = original_embed

    assert baseline.shape == reduced.shape == (1, 10, 32)
    assert torch.isfinite(baseline).all().item()
    assert torch.isfinite(reduced).all().item()

    difference = (baseline - reduced).abs()
    atol, rtol = 1e-4, 1e-4
    report = {
        "discrete_state_input": True,
        "noise_seed": 123,
        "denoise_steps": 10,
        "action_shape": list(baseline.shape),
        "trim_details": trim_details,
        "atol": atol,
        "rtol": rtol,
        "all32_max_abs": difference.max().item(),
        "all32_mean_abs": difference.mean().item(),
        "first7_max_abs": difference[..., :7].max().item(),
        "first7_mean_abs": difference[..., :7].mean().item(),
        "all32_close": torch.allclose(
            baseline, reduced, atol=atol, rtol=rtol
        ),
        "first7_close": torch.allclose(
            baseline[..., :7], reduced[..., :7], atol=atol, rtol=rtol
        ),
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = Path("/home/intern01/vla_lab/outputs/visionzip") / (
        f"action_equivalence_{stamp}"
    )
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out / "actions.npz",
        baseline=baseline.numpy(),
        reduced=reduced.numpy(),
        noise=noise.numpy(),
    )
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== 행동 출력 비교 =====")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("저장 위치:", out, flush=True)
    if not (report["all32_close"] and report["first7_close"]):
        raise AssertionError(
            "입력 정리 전후 행동 출력이 허용오차를 초과했습니다."
        )

    print("행동 출력 동등성 검사: PASS", flush=True)


if __name__ == "__main__":
    main()