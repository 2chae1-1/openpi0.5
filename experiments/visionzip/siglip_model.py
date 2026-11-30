from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class Pi05SigLIP(nn.Module):
    """추출한 π0.5 이미지 인코더를 실행하는 FP32 테스트 모델."""

    def __init__(self, weight_path, device):
        super().__init__()
        self.names = {}

        # 배열마다 한 번만 읽어서 GPU에 보관
        with np.load(weight_path, allow_pickle=False) as archive:
            for index, name in enumerate(archive.files):
                buffer_name = f"weight_{index}"
                array = archive[name]
                tensor = torch.from_numpy(array).to(device)

                self.register_buffer(buffer_name, tensor)
                self.names[name] = buffer_name

        self.depth = self.weight(
            "Transformer/encoderblock/LayerNorm_0/scale"
        ).shape[0]

    def weight(self, name, layer=None):
        tensor = getattr(self, self.names[f"{name}/value"])
        return tensor if layer is None else tensor[layer]

    def layer_norm(self, tokens, prefix, layer=None):
        return F.layer_norm(
            tokens,
            normalized_shape=(tokens.shape[-1],),
            weight=self.weight(f"{prefix}/scale", layer),
            bias=self.weight(f"{prefix}/bias", layer),
            eps=1e-6,
        )

    def forward(self, image, capture_layer=-1):
        # -1이면 마지막 레이어, -2이면 마지막에서 두 번째 레이어
        if not -self.depth <= capture_layer < self.depth:
            raise ValueError("capture_layer가 범위를 벗어났어.")
        capture_layer %= self.depth

        # 1. 패치 변환과 위치 정보 추가
        kernel = self.weight("embedding/kernel")
        kernel = kernel.permute(3, 2, 0, 1).contiguous()

        tokens = F.conv2d(
            image,
            kernel,
            self.weight("embedding/bias"),
            stride=14,
        )
        tokens = tokens.flatten(2).transpose(1, 2)
        tokens = tokens + self.weight("pos_embedding")

        captured_attention = None
        captured_key = None

        # 2. Transformer 27層
        block = "Transformer/encoderblock"
        attn_path = f"{block}/MultiHeadDotProductAttention_0"

        for layer in range(self.depth):
            normalized = self.layer_norm(
                tokens, f"{block}/LayerNorm_0", layer
            )

            def project(name):
                result = torch.einsum(
                    "bnd,dhk->bnhk",
                    normalized,
                    self.weight(f"{attn_path}/{name}/kernel", layer),
                )
                result = result + self.weight(
                    f"{attn_path}/{name}/bias", layer
                )
                return result.permute(0, 2, 1, 3)

            query = project("query")
            key = project("key")
            value = project("value")

            scores = (
                query / (query.shape[-1] ** 0.5)
            ) @ key.transpose(-2, -1)
            attention = scores.softmax(dim=-1)

            context = (attention @ value).permute(0, 2, 1, 3)
            attended = torch.einsum(
                "bnhk,hkd->bnd",
                context,
                self.weight(f"{attn_path}/out/kernel", layer),
            )
            attended = attended + self.weight(
                f"{attn_path}/out/bias", layer
            )
            tokens = tokens + attended

            # MLP: 정규화 → Linear → GELU → Linear → 잔차 연결
            normalized = self.layer_norm(
                tokens, f"{block}/LayerNorm_1", layer
            )
            mlp_path = f"{block}/MlpBlock_0"

            hidden = (
                normalized
                @ self.weight(f"{mlp_path}/Dense_0/kernel", layer)
                + self.weight(f"{mlp_path}/Dense_0/bias", layer)
            )
            hidden = F.gelu(hidden, approximate="tanh")
            hidden = (
                hidden
                @ self.weight(f"{mlp_path}/Dense_1/kernel", layer)
                + self.weight(f"{mlp_path}/Dense_1/bias", layer)
            )
            tokens = tokens + hidden

            # 필요한 한 레이어의 정보만 보관
            if layer == capture_layer:
                captured_attention = attention
                captured_key = key

        # 3. 마지막 정규화와 언어 모델 차원으로 변환
        tokens = self.layer_norm(tokens, "Transformer/encoder_norm")
        output = (
            tokens @ self.weight("head/kernel")
            + self.weight("head/bias")
        )

        return output, captured_attention, captured_key


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU를 사용할 수 없어.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("사용할 GPU 한 대만 지정해 줘.")

    device = torch.device("cuda:0")
    free_bytes, _ = torch.cuda.mem_get_info(device)
    print(f"GPU 여유: {free_bytes / 1024**3:.2f} GiB", flush=True)

    # 실험을 시작하기 위한 보수적인 여유 공간 기준
    if free_bytes < 2.5 * 1024**3:
        raise RuntimeError("GPU 여유가 2.5GiB 미만이라 중단했어.")

    weight_path = (
        Path.home() / "vla_lab/checkpoints/pi05_siglip_fp32.npz"
    )

    print("SigLIP 가중치 로드 중...", flush=True)
    model = Pi05SigLIP(weight_path, device).eval()

    torch.manual_seed(42)
    image = torch.rand(1, 3, 224, 224).to(device) * 2 - 1

    print(f"Transformer {model.depth}개 레이어 실행 중...", flush=True)
    output, attention, key = model(image, capture_layer=-1)

    assert tuple(output.shape) == (1, 256, 2048)
    assert tuple(attention.shape) == (1, 16, 256, 256)
    assert tuple(key.shape) == (1, 16, 256, 72)

    for tensor in (output, attention, key):
        assert torch.isfinite(tensor).all().item()

    assert torch.allclose(
        attention.sum(dim=-1),
        torch.ones_like(attention.sum(dim=-1)),
        atol=1e-5,
        rtol=0,
    )

    print("사용 GPU:", torch.cuda.get_device_name(0))
    print("최종 이미지 토큰:", tuple(output.shape))
    print("마지막 레이어 Attention:", tuple(attention.shape))
    print("마지막 레이어 Key:", tuple(key.shape))
    print("기본 검사: 통과")
    print(
        "PyTorch 최대 할당 메모리:",
        f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB",
    )


if __name__ == "__main__":
    main()