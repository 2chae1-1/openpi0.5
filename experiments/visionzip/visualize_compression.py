from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from siglip_model import Pi05SigLIP
from visionzip import compress_tokens


def show_patches(image, dominant_positions, contextual_positions=()):
    # 선택 영역을 보기 위한 배경
    dark = (np.array(image, dtype=np.float32) * 0.25).astype(np.uint8)
    panel = Image.fromarray(dark)

    groups = [
        (dominant_positions, (255, 220, 0)),
        (contextual_positions, (0, 220, 255)),
    ]

    for positions, color in groups:
        for index in positions:
            row, column = divmod(index, 16)
            left, top = column * 14, row * 14
            box = (left, top, left + 14, top + 14)

            # 대표位置의 원본 패치를 표시하는 것임.
            # 병합된 벡터를 이미지로 복원한 결과는 아님.
            panel.paste(image.crop(box), box)
            draw = ImageDraw.Draw(panel)
            draw.rectangle(
                (left, top, left + 13, top + 13),
                outline=color,
                width=2,
            )

    return panel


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

    dominant = details["dominant_indices"][0].cpu().tolist()
    contextual = details["contextual_indices"][0].cpu().tolist()

    selected_panel = show_patches(image, dominant)
    merged_panel = show_patches(image, dominant, contextual)

    comparison = Image.new("RGB", (672, 280), "white")
    comparison.paste(image, (0, 28))
    comparison.paste(selected_panel, (224, 28))
    comparison.paste(merged_panel, (448, 28))

    draw = ImageDraw.Draw(comparison)
    draw.text((8, 7), "Original: 256 tokens", fill="black")
    draw.text((232, 7), "Selection only: 96", fill="black")
    draw.text((456, 7), "96 + 32 contextual = 128", fill="black")
    draw.text(
        (8, 258),
        "Yellow: dominant | Cyan: group anchors, not merged pixels",
        fill="black",
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = root / "runs" / f"compression_view_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    output = output_dir / "comparison_96_128.png"
    comparison.save(output)

    print("압축 후:", tuple(compressed.shape))
    print("노란색 위치:", len(dominant))
    print("하늘색 대표 위치:", len(contextual))
    print("병합에 포함된 토큰:", int(details["group_sizes"].sum().item()))
    print("비교 이미지:", output)


if __name__ == "__main__":
    main()