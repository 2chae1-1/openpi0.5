from pathlib import Path

import numpy as np
from PIL import Image
import torch

from siglip_model import Pi05SigLIP
from visionzip import compress_tokens


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU를 사용할 수 없어.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("사용할 GPU 한 대만 지정해 줘.")

    device = torch.device("cuda:0")
    free_bytes, _ = torch.cuda.mem_get_info(device)

    if free_bytes < 2.5 * 1024**3:
        raise RuntimeError("GPU 여유가 부족해서 중단했어.")

    root = Path.home() / "vla_lab"

    # 앞선 시각화와 동일한 이미지·전처리 사용
    with Image.open(root / "data/libero_base_frame.png") as source:
        image = source.convert("RGB").resize(
            (224, 224), Image.Resampling.BILINEAR
        )

    array = np.array(image, dtype=np.float32) / 127.5 - 1
    tensor = (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
        .to(device)
    )

    print("SigLIP 실행 중...", flush=True)
    model = Pi05SigLIP(
        root / "checkpoints/pi05_siglip_fp32.npz", device
    ).eval()
    tokens, attention, key = model(tensor, capture_layer=-1)

    compressed, details = compress_tokens(
        tokens, attention, key,
        dominant_count=96,
        contextual_count=32,
    )

    sizes = details["group_sizes"]
    indices = details["dominant_indices"]

    assert tuple(compressed.shape) == (1, 128, 2048)
    assert torch.isfinite(compressed).all().item()
    assert (sizes >= 1).all().item()
    assert sizes.sum().item() == 160

    # 중요한 96개 벡터는 바뀌지 않았는지 확인
    expected = tokens.gather(
        1, indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
    )
    assert torch.equal(compressed[:, :96], expected)

    # 평균 × 그룹 크기의 합이 원래 전체 토큰 합을 보존하는지 확인
    restored_sum = (
        compressed[:, :96].double().sum(dim=1)
        + (
            compressed[:, 96:].double()
            * sizes.double().unsqueeze(-1)
        ).sum(dim=1)
    )
    torch.testing.assert_close(
        restored_sum,
        tokens.double().sum(dim=1),
        atol=1e-3,
        rtol=1e-4,
    )

    print("압축 전:", tuple(tokens.shape))
    print("압축 후:", tuple(compressed.shape))
    print("그룹별 토큰 수:", sizes[0].int().cpu().tolist())
    print("병합에 포함된 토큰 수:", int(sizes.sum().item()))
    print("선택 벡터 보존·병합 합계 검사: 통과")


if __name__ == "__main__":
    main()