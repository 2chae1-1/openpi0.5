import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gc

import torch
from safetensors import safe_open
from torch import nn
from torch.ao.nn.quantized.dynamic import Linear as Int8Linear
from torch.ao.quantization import quantize_dynamic
from transformers import GemmaConfig
from transformers.models.gemma.modeling_gemma import GemmaMLP


CHECKPOINT = (
    "/data/intern01/checkpoints/pi05_libero_bf16/model.safetensors"
)
PREFIX = (
    "paligemma_with_expert.paligemma.model."
    "language_model.layers.0.mlp."
)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(123)

    if "x86" not in torch.backends.quantized.supported_engines:
        raise RuntimeError("x86 양자화 backend를 사용할 수 없습니다.")
    torch.backends.quantized.engine = "x86"

    print("첫 번째 언어모델 FFN 가중치만 읽는 중...", flush=True)
    names = ("gate_proj", "up_proj", "down_proj")
    weights = {}

    with safe_open(CHECKPOINT, framework="pt", device="cpu") as f:
        for name in names:
            key = name + ".weight"
            weights[key] = f.get_tensor(PREFIX + key).float()

    intermediate, hidden = weights["gate_proj.weight"].shape
    assert tuple(weights["up_proj.weight"].shape) == (intermediate, hidden)
    assert tuple(weights["down_proj.weight"].shape) == (hidden, intermediate)

    config = GemmaConfig(
        hidden_size=hidden,
        intermediate_size=intermediate,
        hidden_act="gelu_pytorch_tanh",
        hidden_activation="gelu_pytorch_tanh",
    )
    original = GemmaMLP(config).float().eval()
    original.load_state_dict(weights, strict=True)
    del weights
    gc.collect()

    parameter_count = sum(p.numel() for p in original.parameters())
    print(f"FFN 크기: {hidden} → {intermediate} → {hidden}")
    print(f"가중치 수: {parameter_count:,}")
    print("INT8 변환 중...", flush=True)

    quantized = quantize_dynamic(
        original,
        qconfig_spec={nn.Linear},
        dtype=torch.qint8,
        inplace=False,
    ).eval()

    for name in names:
        layer = getattr(quantized, name)
        assert isinstance(layer, Int8Linear), name
        assert layer.weight().dtype == torch.qint8, name

    # 실제 관측 활성값이 아닌 임의 입력으로 실행 호환성만 확인한다.
    with torch.inference_mode():
        for scale in (0.1, 1.0, 3.0):
            x = torch.randn(1, 32, hidden) * scale
            reference = original(x)
            result = quantized(x)

            assert result.shape == reference.shape
            assert result.dtype == torch.float32
            assert torch.isfinite(reference).all()
            assert torch.isfinite(result).all()

            error = result - reference
            relative_l2 = (
                error.norm() / reference.norm().clamp_min(1e-12)
            ).item()

            print(
                f"입력 배율={scale:.1f} | "
                f"MAE={error.abs().mean().item():.6f} | "
                f"최대오차={error.abs().max().item():.6f} | "
                f"상대L2={relative_l2:.6f}",
                flush=True,
            )

    print("PASS: 실제 가중치 FFN 하나의 INT8 변환·실행 통과")
    print("실제 관측·행동 정확도·추론 속도는 아직 검증하지 않았습니다.")


if __name__ == "__main__":
    main()