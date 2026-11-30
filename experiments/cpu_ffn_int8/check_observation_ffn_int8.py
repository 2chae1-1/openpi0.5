import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# 기존 평가 서버가 사용하는 선두 4개 CPU를 피한다.
if hasattr(os, "sched_getaffinity"):
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) <= 4:
        raise RuntimeError("評価用CPUを避けられません。評価終了後に実行してください。")
    os.sched_setaffinity(0, {allowed[4]})

import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "visionzip"),
)

import numpy as np
import safetensors.torch
import torch
from torch import nn
from torch.ao.quantization import quantize_dynamic

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks
from openpi.policies.libero_policy import LiberoInputs
from openpi.policies.policy import Policy
from openpi.shared import normalize

from inspect_libero10_inputs import (
    LocalTokenizer, OBS_PATH, STATS_DIR, TOKENIZER_PATH,
)
from prefix_inputs import prepare_prefix_inputs


class CaptureComplete(Exception):
    pass


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    available = next(
        int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    ) / 1024**2
    if available < 32:
        raise RuntimeError(f"RAM不足: available={available:.1f} GiB")

    if "x86" not in torch.backends.quantized.supported_engines:
        raise RuntimeError("x86 양자화 backend가 없습니다.")
    torch.backends.quantized.engine = "x86"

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

    print("CPU FP32 모델 로딩 중...", flush=True)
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

    root = model.paligemma_with_expert
    root.paligemma.language_model.config._attn_implementation = "eager"
    mlp = root.paligemma.language_model.layers[0].mlp
    captured = {}

    def capture_input(_module, args):
        captured["x"] = args[0].detach().clone()
        raise CaptureComplete()

    hook = mlp.register_forward_pre_hook(capture_input)

    def capture_sampler(_device, observation, *, noise, num_steps):
        images, masks, tokens, token_mask, _state = (
            model._preprocess_observation(observation, train=False)
        )
        images, masks, tokens, token_mask, details = (
            prepare_prefix_inputs(images, masks, tokens, token_mask)
        )
        print("입력 정리:", details, flush=True)

        prefix, pad, att = model.embed_prefix(
            images, masks, tokens, token_mask
        )
        print("원본 이미지 토큰 유지, prefix:", prefix.shape, flush=True)

        root.forward(
            attention_mask=model._prepare_attention_masks_4d(
                make_att_2d_masks(pad, att)
            ),
            position_ids=torch.cumsum(pad, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[prefix, None],
            use_cache=True,
        )
        raise RuntimeError("첫 FFN 입력을 포착하지 못했습니다.")

    tokenizer = LocalTokenizer(TOKENIZER_PATH, config.max_token_len)
    stats = normalize.load(STATS_DIR)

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
        sample_kwargs={"num_steps": 10},
        is_pytorch=True,
        pytorch_device="cpu",
    )
    policy._sample_actions = capture_sampler

    with np.load(OBS_PATH, allow_pickle=False) as saved:
        observation = {
            key: saved[key].copy()
            for key in (
                "observation/image",
                "observation/wrist_image",
                "observation/state",
            )
        }
        observation["prompt"] = saved["prompt"].item()

    print("실제 관측 → 첫 FFN 입력 수집 중...", flush=True)
    try:
        policy.infer(
            observation,
            noise=np.zeros((10, 32), dtype=np.float32),
        )
    except CaptureComplete:
        print("첫 FFN 직전에서 정상 중단", flush=True)
    finally:
        hook.remove()

    x = captured["x"]
    assert x.device.type == "cpu"
    assert x.dtype == torch.float32
    assert torch.isfinite(x).all()

    print("실제 FFN 입력:", tuple(x.shape))
    print("INT8 변환 중...", flush=True)
    quantized = quantize_dynamic(
        mlp, {nn.Linear}, dtype=torch.qint8, inplace=False
    ).eval()

    reference = mlp(x)
    result = quantized(x)
    assert result.shape == reference.shape
    assert result.dtype == torch.float32
    assert torch.isfinite(reference).all()
    assert torch.isfinite(result).all()

    error = result - reference
    relative_l2 = error.norm() / reference.norm().clamp_min(1e-12)
    cosine = torch.nn.functional.cosine_similarity(
        reference.flatten(), result.flatten(), dim=0
    )

    print(f"평균 절대 오차: {error.abs().mean().item():.6f}")
    print(f"최대 절대 오차: {error.abs().max().item():.6f}")
    print(f"상대 L2 오차: {relative_l2.item():.6f}")
    print(f"출력 코사인 유사도: {cosine.item():.6f}")
    print("PASS: 실제 관측의 첫 FFN 입력으로 INT8 실행 통과")
    print("행동·성공률·속도 검증은 아직 아닙니다.")


if __name__ == "__main__":
    main()