import os

# torch/transformers를 불러오기 전에 GPU를 숨긴다.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch
from torch import nn
from torch.ao.nn.quantized.dynamic import Linear as Int8Linear
from torch.ao.quantization import quantize_dynamic
from transformers import GemmaConfig
from transformers.models.gemma.modeling_gemma import GemmaMLP


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(123)

    supported = torch.backends.quantized.supported_engines
    if "x86" not in supported:
        raise RuntimeError(f"x86 양자화 backend 없음: {supported}")
    torch.backends.quantized.engine = "x86"

    # 실제 설치된 GemmaMLP를 사용하되, 크기는 작게 설정한다.
    config = GemmaConfig(
        hidden_size=128,
        intermediate_size=512,
        hidden_act="gelu_pytorch_tanh",
    )
    original = GemmaMLP(config).float().eval()

    quantized = quantize_dynamic(
        original,
        qconfig_spec={nn.Linear},
        dtype=torch.qint8,
        inplace=False,
    ).eval()

    for name in ("gate_proj", "up_proj", "down_proj"):
        module = getattr(quantized, name)
        if not isinstance(module, Int8Linear):
            raise RuntimeError(f"{name}: INT8 변환 실패")
        print(f"{name}: {type(module).__name__}, "
              f"weight={module.weight().dtype}")

    x = torch.randn(1, 32, 128, dtype=torch.float32)

    with torch.inference_mode():
        reference = original(x)
        result = quantized(x)

    assert result.shape == reference.shape
    assert result.dtype == torch.float32
    assert torch.isfinite(result).all()

    error = result - reference
    relative_l2 = (
        error.norm() / reference.norm().clamp_min(1e-12)
    ).item()

    print("입력:", tuple(x.shape), x.dtype, x.device)
    print("출력:", tuple(result.shape), result.dtype, result.device)
    print(f"평균 절대 오차: {error.abs().mean().item():.8f}")
    print(f"최대 절대 오차: {error.abs().max().item():.8f}")
    print(f"상대 L2 오차: {relative_l2:.6f}")
    print("PASS: 작은 Gemma FFN의 CPU INT8 변환·실행 통과")
    print("주의: 실제 체크포인트의 행동 정확도·속도 결과가 아닙니다.")


if __name__ == "__main__":
    main()