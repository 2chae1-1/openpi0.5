from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU를 사용할 수 없어.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("사용할 GPU 한 대만 지정해 줘.")

    device = torch.device("cuda:0")
    weight_path = (
        Path.home() / "vla_lab/checkpoints/pi05_siglip_fp32.npz"
    )

    with np.load(weight_path, allow_pickle=False) as weights:
        def load(name, first_layer=False):
            array = weights[f"{name}/value"]

            # 27개 레이어 중 첫 번째 가중치만 사용
            if first_layer:
                array = array[0]

            # 필요한 부분만 복사해서 GPU로 전송
            return torch.from_numpy(array.copy()).to(device)

        # 1. 이미지 → 패치 토큰
        kernel = load("embedding/kernel")
        kernel = kernel.permute(3, 2, 0, 1).contiguous()

        # 사진 대신 재현 가능한 테스트 입력 사용
        torch.manual_seed(42)
        image = torch.rand(1, 3, 224, 224).to(device) * 2 - 1

        patches = F.conv2d(
            image, kernel, load("embedding/bias"), stride=14
        )
        tokens = patches.flatten(2).transpose(1, 2)
        tokens = tokens + load("pos_embedding")

        block = "Transformer/encoderblock"
        attention_path = (
            f"{block}/MultiHeadDotProductAttention_0"
        )

        # 2. Attention에 넣기 전 정규화
        normalized = F.layer_norm(
            tokens,
            normalized_shape=(1152,),
            weight=load(f"{block}/LayerNorm_0/scale", True),
            bias=load(f"{block}/LayerNorm_0/bias", True),
            eps=1e-6,
        )

        # 3. 토큰으로부터 Query, Key, Value 생성
        def project(name):
            weight = load(f"{attention_path}/{name}/kernel", True)
            bias = load(f"{attention_path}/{name}/bias", True)

            # [1, 256, 1152] → [1, 256, 16, 72]
            result = torch.einsum(
                "bnd,dhk->bnhk", normalized, weight
            ) + bias

            # [1, 16, 256, 72]
            return result.permute(0, 2, 1, 3)

        query = project("query")
        key = project("key")
        value = project("value")

        # 4. 어느 토큰을 얼마나 참고할지 계산
        scores = (query / (72 ** 0.5)) @ key.transpose(-2, -1)
        attention = scores.softmax(dim=-1)

        # 5. Attention 비율에 따라 Value 정보를 모음
        context = attention @ value
        context = context.permute(0, 2, 1, 3)

        output = torch.einsum(
            "bnhk,hkd->bnd",
            context,
            load(f"{attention_path}/out/kernel", True),
        )
        output = output + load(f"{attention_path}/out/bias", True)

        # 원래 토큰에 참고한 정보를 더함
        tokens_after_attention = tokens + output

    assert tuple(attention.shape) == (1, 16, 256, 256)
    assert tuple(key.shape) == (1, 16, 256, 72)
    assert torch.isfinite(tokens_after_attention).all().item()
    assert torch.isfinite(attention).all().item()

    # 각 토큰이 참고하는 비율의 합은 약 1이어야 함
    sum_error = (attention.sum(dim=-1) - 1).abs().max().item()
    assert sum_error < 1e-5

    print("사용 GPU:", torch.cuda.get_device_name(0))
    print("입력 토큰:", tuple(tokens.shape))
    print("Attention:", tuple(attention.shape))
    print("Key:", tuple(key.shape))
    print("Attention 이후 토큰:", tuple(tokens_after_attention.shape))
    print("Attention 합 검사: 통과")
    print("NaN·Inf 검사: 통과")


if __name__ == "__main__":
    main()