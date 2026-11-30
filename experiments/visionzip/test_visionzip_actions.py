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
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import safetensors.torch
import torch

from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

from inspect_libero10_inputs import OBS_PATH, main as prepare_observation
from test_real_action_equivalence import make_observation
from split_t400 import attach_split_sampler
from visionzip_runtime import VisionZipPrefix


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

    row = subprocess.check_output(
        [
            "nvidia-smi", "-i", UUID,
            "--query-gpu=name,uuid,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    name, actual_uuid, free_mib = [value.strip() for value in row.split(",")]
    print("GPU 사전 확인:", row, flush=True)
    if "T400" not in name or actual_uuid != UUID:
        raise RuntimeError("지정한 T400을 확인하지 못했습니다.")
    if int(free_mib) < 2560:
        raise RuntimeError("사용 가능한 VRAM이 2560MiB 미만입니다.")

    data = prepare_observation()
    if data is None:
        raise RuntimeError("입력 준비 함수가 관측을 반환하지 않았습니다.")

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
    runtime = VisionZipPrefix(model)

    generator = torch.Generator(device="cpu").manual_seed(123)
    noise = torch.randn(
        (1, 10, 32), generator=generator, dtype=torch.float32
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = Path("/home/intern01/vla_lab/outputs/visionzip") / (
        f"visionzip_actions_{stamp}"
    )
    out.mkdir(parents=True, exist_ok=False)

    report = {
        "stage": "single_observation_connection_check",
        "observation_path": str(OBS_PATH),
        "discrete_state_input": True,
        "noise_seed": 123,
        "denoise_steps": 10,
        "warmup_runs": 0,
        "runs_per_mode": 1,
        "timing_scope": "sampler_only_excludes_input_transforms",
        "rollout_success_rate": None,
        "results": [],
    }

    try:
        for mode in ("dense", "select96", "merge128"):
            runtime.set_mode(mode)
            observation = make_observation(data)
            input_noise = noise.clone()

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            print(f"\n===== {mode} 행동 생성 중 =====", flush=True)
            start = perf_counter()
            actions = sampler._sample_actions(
                "cpu",
                observation,
                noise=input_noise,
                num_steps=10,
            )
            torch.cuda.synchronize()
            elapsed_ms = (perf_counter() - start) * 1000

            if actions.shape != (1, 10, 32):
                raise RuntimeError(f"행동 형식 오류: {actions.shape}")
            if not torch.isfinite(actions).all().item():
                raise RuntimeError("행동 출력에 NaN 또는 Inf가 있습니다.")

            result = {
                **runtime.last_metrics,
                "sampler_ms": elapsed_ms,
                "peak_allocated_mib": (
                    torch.cuda.max_memory_allocated() / 1024**2
                ),
                "action_shape": list(actions.shape),
                "finite": True,
            }
            report["results"].append(result)

            np.savez_compressed(
                out / f"{mode}_actions.npz",
                actions=actions.cpu().numpy(),
                noise=noise.numpy(),
            )
            (out / "report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    finally:
        runtime.close()

    print("\n세 조건 행동 생성 검사: PASS")
    print("결과 저장:", out, flush=True)


if __name__ == "__main__":
    main()