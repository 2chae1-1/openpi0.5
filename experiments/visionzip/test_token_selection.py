from pathlib import Path

import torch

from siglip_model import Pi05SigLIP
from visionzip import select_dominant_tokens


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU를 사용할 수 없어.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("사용할 GPU 한 대만 지정해 줘.")

    device = torch.device("cuda:0")
    free_bytes, _ = torch.cuda.mem_get_info(device)
    print(f"GPU 여유: {free_bytes / 1024**3:.2f} GiB", flush=True)

    if free_bytes < 2.5 * 1024**3:
        raise RuntimeError("GPU 여유가 2.5GiB 미만이라 중단했어.")

    weight_path = (
        Path.home() / "vla_lab/checkpoints/pi05_siglip_fp32.npz"
    )

    print("SigLIP 가중치 로드 중...", flush=True)
    model = Pi05SigLIP(weight_path, device).eval()

    # 아직 실제 사진이 아닌, 연결 확인용 테스트 입력
    torch.manual_seed(42)
    image = torch.rand(1, 3, 224, 224).to(device) * 2 - 1

    # 이번 연결 검사는 마지막 레이어의 Attention을 사용
    tokens, attention, _ = model(image, capture_layer=-1)

    selected, indices, scores = select_dominant_tokens(
        tokens,
        attention,
        keep_tokens=96,
    )

    assert tuple(selected.shape) == (1, 96, 2048)
    assert indices.unique().numel() == 96
    assert torch.isfinite(selected).all().item()
    assert torch.isfinite(scores).all().item()

    # 선택된 벡터가 원본의 해당 위치와 정확히 같은지 확인
    assert torch.equal(selected, tokens[:, indices[0], :])

    print("사용 GPU:", torch.cuda.get_device_name(0))
    print("선택 전:", tuple(tokens.shape))
    print("선택 후:", tuple(selected.shape))
    print("유지한 토큰 비율: 37.5%")
    print("선택된 위치 앞 10개:", indices[0, :10].cpu().tolist())
    print("연결 검사: 통과")


if __name__ == "__main__":
    main()