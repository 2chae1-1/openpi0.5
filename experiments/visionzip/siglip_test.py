from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main():
    # 서버에 추출해 둔 SigLIP 가중치 위치
    weight_path = (
        Path.home()
        / "vla_lab/checkpoints/pi05_siglip_fp32.npz"
    )

    if not weight_path.is_file():
        raise FileNotFoundError(f"가중치 파일이 없어: {weight_path}")

    if not torch.cuda.is_available():
        raise RuntimeError("GPU를 사용할 수 없어.")

    # 이 테스트에서는 GPU가 한 대만 보이도록 설정해야 함
    if torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA_VISIBLE_DEVICES로 GPU 1번만 지정해 줘.")

    # 전체 모델이 아닌, 첫 패치 변환에 필요한 배열만 읽음
    with np.load(weight_path, allow_pickle=False) as weights:
        kernel = torch.from_numpy(weights["embedding/kernel/value"])
        bias = torch.from_numpy(weights["embedding/bias/value"])
        position = torch.from_numpy(weights["pos_embedding/value"])

    # JAX → PyTorch의 Conv2d 가중치 배치로 변환
    # [14, 14, 3, 1152] → [1152, 3, 14, 14]
    kernel = kernel.permute(3, 2, 0, 1).contiguous()

    # 외부에서 선택한 물리 GPU 1번은 코드 안에서 cuda:0으로 보임
    device = torch.device("cuda:0")

    with torch.inference_mode():
        # 연결 확인용 이미지: 모든 픽셀 값이 0인 테스트 입력
        image = torch.zeros(1, 3, 224, 224, device=device)

        # 14×14 영역마다 학습된 변환을 적용
        patches = F.conv2d(
            image,
            kernel.to(device),
            bias.to(device),
            stride=14,
        )

        # [1, 1152, 16, 16] → [1, 256, 1152]
        tokens = patches.flatten(2).transpose(1, 2)

        # 각 패치의 위치 정보 추가
        tokens = tokens + position.to(device)

        assert tuple(tokens.shape) == (1, 256, 1152)
        finite = torch.isfinite(tokens).all().item()
        assert finite, "출력에 NaN 또는 Inf가 있어."

    print("사용 GPU:", torch.cuda.get_device_name(0))
    print("입력 이미지:", tuple(image.shape))
    print("패치 변환 결과:", tuple(patches.shape))
    print("이미지 토큰:", tuple(tokens.shape))
    print("NaN·Inf 없이 정상:", finite)


if __name__ == "__main__":
    main()