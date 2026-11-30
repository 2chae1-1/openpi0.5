from datetime import datetime
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw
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
        raise RuntimeError("GPU 여유가 부족해서 중단했어.")

    root = Path.home() / "vla_lab"
    image_path = root / "data/libero_base_frame.png"
    weight_path = root / "checkpoints/pi05_siglip_fp32.npz"

    # 이번 이미지는 정사각형이므로 224×224로 크기 변환
    # 시각화용 전처리이며, 최종 평가에서는 원본 전처리와 맞출 예정
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize(
            (224, 224),
            resample=Image.Resampling.BILINEAR,
        )

    # RGB [0, 255] → float32 [-1, 1]
    array = np.array(image, dtype=np.float32) / 127.5 - 1.0

    # [H, W, C] → [1, C, H, W]
    tensor = (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
        .to(device)
    )

    print("SigLIP 실행 중...", flush=True)
    model = Pi05SigLIP(weight_path, device).eval()
    tokens, attention, _ = model(tensor, capture_layer=-1)

    selected, indices, scores = select_dominant_tokens(
        tokens, attention, keep_tokens=96
    )
    positions = indices[0].cpu().tolist()

    # 전체 이미지를 어둡게 만들고 선택된 패치만 원래 밝기로 복원
    dark = (np.array(image, dtype=np.float32) * 0.25).astype(np.uint8)
    overlay = Image.fromarray(dark)

    patch_size = 14
    grid_width = 16

    for index in positions:
        row, column = divmod(index, grid_width)
        left = column * patch_size
        top = row * patch_size
        box = (left, top, left + patch_size, top + patch_size)
        overlay.paste(image.crop(box), box)

    # 선택된 패치에 노란 테두리 표시
    draw = ImageDraw.Draw(overlay)
    for index in positions:
        row, column = divmod(index, grid_width)
        left = column * patch_size
        top = row * patch_size
        draw.rectangle(
            (left, top, left + patch_size - 1, top + patch_size - 1),
            outline=(255, 220, 0),
            width=1,
        )

    # 왼쪽: 입력 / 오른쪽: 선택 영역
    comparison = Image.new("RGB", (448, 248), color="white")
    comparison.paste(image, (0, 24))
    comparison.paste(overlay, (224, 24))

    labels = ImageDraw.Draw(comparison)
    labels.text((8, 5), "Input: 256 tokens", fill="black")
    labels.text((232, 5), "Selected: 96 tokens", fill="black")

    # 실행마다 별도 폴더에 저장
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = root / "runs" / f"selection_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    comparison.save(output_dir / "comparison.png")
    image.save(output_dir / "input_224.png")

    details = {
        "source_image": str(image_path),
        "capture_layer": -1,
        "keep_tokens": 96,
        "selected_indices": positions,
        "importance_scores": scores[0].cpu().tolist(),
        "preprocessing": "PIL bilinear 224x224; RGB scaled to [-1, 1]",
    }
    (output_dir / "selection.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )

    print("선택 전:", tuple(tokens.shape))
    print("선택 후:", tuple(selected.shape))
    print("비교 이미지:", output_dir / "comparison.png")
    print("선택 기록:", output_dir / "selection.json")


if __name__ == "__main__":
    main()