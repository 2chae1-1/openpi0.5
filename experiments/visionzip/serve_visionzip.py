import os

UUID = "GPU-4c59f2ca-aca6-62ba-c50a-b4e9c716ba96"
os.environ["CUDA_VISIBLE_DEVICES"] = UUID
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "4"

if hasattr(os, "sched_getaffinity"):
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, allowed[:4])

import argparse
import json
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from time import perf_counter

import numpy as np
import safetensors.torch
import torch

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.policies.libero_policy import LiberoInputs, LiberoOutputs
from openpi.policies.policy import Policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.shared import normalize

from inspect_libero10_inputs import (
    LocalTokenizer, OBS_PATH, STATS_DIR, TOKENIZER_PATH,
)
from split_t400_timed import attach_timed_split_sampler
from visionzip_runtime import VisionZipPrefix


class MeasuredPolicy:
    def __init__(self, policy, runtime, sample_metrics, log_path):
        self.policy = policy
        self.runtime = runtime
        self.sample_metrics = sample_metrics
        self.log_path = log_path
        self.generator = torch.Generator(device="cpu")
        self.sequence_seed = 123
        self.noise_index = 0
        self.generator.manual_seed(self.sequence_seed)

    @torch.inference_mode()
    def infer(self, observation):
        request = dict(observation)
        mode = request.pop("benchmark_mode", "dense")
        context = request.pop("benchmark_context", {})
        seed = request.pop("benchmark_noise_seed", None)

        if mode not in ("dense", "merge128"):
            raise ValueError(f"이번 평가 대상이 아닌 조건입니다: {mode}")
        if not isinstance(context, dict):
            raise ValueError("benchmark_context는 딕셔너리여야 합니다.")

        if seed is not None:
            self.sequence_seed = int(seed)
            self.generator.manual_seed(self.sequence_seed)
            self.noise_index = 0

        self.runtime.set_mode(mode)
        noise = torch.randn(
            (10, 32), generator=self.generator, dtype=torch.float32
        ).numpy()

        torch.cuda.synchronize()
        start = perf_counter()
        result = self.policy.infer(request, noise=noise)
        torch.cuda.synchronize()
        infer_ms = (perf_counter() - start) * 1000

        actions = np.asarray(result["actions"])
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise RuntimeError(f"유효하지 않은 행동 출력: {actions.shape}")

        metrics = {
            **self.sample_metrics,
            "policy_infer_ms": infer_ms,
            "sequence_seed": self.sequence_seed,
            "noise_index": self.noise_index,
            "context": context,
        }
        self.noise_index += 1

        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics, ensure_ascii=False) + "\n")

        print(
            f"{mode}: prefix={metrics['prefix_tokens']}, "
            f"추론={infer_ms:.1f}ms, "
            f"준비실행={bool(context.get('warmup', False))}",
            flush=True,
        )
        return {**result, "benchmark_metrics": metrics}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()
    torch.set_num_threads(4)

    available = next(
        int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    ) / 1024**2
    if available < 32:
        raise RuntimeError("사용 가능한 RAM이 32GiB 미만입니다.")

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
    stats = normalize.load(STATS_DIR)
    tokenizer = LocalTokenizer(TOKENIZER_PATH, config.max_token_len)

    print("π0.5 CPU FP32 로딩 중...", flush=True)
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

    policy = Policy(
        model,
        transforms=[
            transforms.InjectDefaultPrompt(None),
            LiberoInputs(model_type=config.model_type),
            transforms.Normalize(stats, use_quantiles=True),
            transforms.ResizeImages(224, 224),
            transforms.TokenizePrompt(
                tokenizer, discrete_state_input=True
            ),
            transforms.PadStatesAndActions(config.action_dim),
        ],
        output_transforms=[
            transforms.Unnormalize(stats, use_quantiles=True),
            LiberoOutputs(),
        ],
        sample_kwargs={"num_steps": 10},
        is_pytorch=True,
        pytorch_device="cpu",
    )
    runtime = VisionZipPrefix(model)
    sample_metrics = attach_timed_split_sampler(
        policy, model, runtime
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = Path("/home/intern01/vla_lab/outputs/visionzip") / (
        f"server_{stamp}"
    )
    out.mkdir(parents=True, exist_ok=False)

    packages = {}
    for name in (
        "torch", "numpy", "transformers", "jax", "flax",
        "chex", "toolz", "tqdm-loggable", "numpydantic",
        "pydantic", "pydantic-core",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None

    (out / "session.json").write_text(
        json.dumps({
            "modes": ["dense", "merge128"],
            "discrete_state_input": True,
            "denoise_steps": 10,
            "gpu_uuid": UUID,
            "norm_stats_dir": str(STATS_DIR),
            "tokenizer_path": str(TOKENIZER_PATH),
            "packages": packages,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    measured = MeasuredPolicy(
        policy, runtime, sample_metrics, out / "requests.jsonl"
    )

    with np.load(OBS_PATH, allow_pickle=False) as saved:
        warmup = {
            key: saved[key].copy()
            for key in (
                "observation/image",
                "observation/wrist_image",
                "observation/state",
            )
        }
        warmup["prompt"] = saved["prompt"].item()

    for mode in ("dense", "merge128"):
        print(f"{mode} 준비 실행 중...", flush=True)
        measured.infer({
            **warmup,
            "benchmark_mode": mode,
            "benchmark_noise_seed": 123,
            "benchmark_context": {"warmup": True},
        })

    print("기록 폴더:", out, flush=True)
    print(f"서버 준비 완료: 127.0.0.1:{args.port}", flush=True)

    WebsocketPolicyServer(
        measured,
        host="127.0.0.1",
        port=args.port,
        metadata={
            "experiment": "visionzip_libero10",
            "modes": ["dense", "merge128"],
            "discrete_state_input": True,
            "denoise_steps": 10,
            "log_dir": str(out),
        },
    ).serve_forever()


if __name__ == "__main__":
    main()