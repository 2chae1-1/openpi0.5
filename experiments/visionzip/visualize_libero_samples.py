from datetime import datetime
from io import BytesIO
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
import torch

from siglip_model import Pi05SigLIP
from visionzip import compress_tokens
from visualize_compression import show_patches


def read_image(record, dataset):
    """Parquet에 저장된 이미지 바이트 또는 경로를 읽는다."""
    if isinstance(record, dict):
        if record.get("bytes") is not None:
            source = BytesIO(record["bytes"])
        elif record.get("path"):
            source = Path(record["path"])
            if not source.is_absolute():
                source = dataset / source
        else:
            raise ValueError("이미지 bytes와 path가 모두 없어.")
    elif isinstance(record, bytes):
        source = BytesIO(record)
    else:
        raise TypeError(f"지원하지 않는 이미지 형식: {type(record)}")

    with Image.open(source) as image:
        return image.convert("RGB")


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
    dataset = Path(
        "/data/intern01/cache/huggingface/lerobot/"
        "physical-intelligence/libero"
    )

    info = json.loads(
        (dataset / "meta/info.json").read_text(encoding="utf-8")
    )

    # 서로 다른 작업을 가진 에피소드 3개 선택
    episodes = []
    seen_tasks = set()

    with (dataset / "meta/episodes.jsonl").open(
        encoding="utf-8"
    ) as file:
        for line in file:
            episode = json.loads(line)
            task = tuple(episode["tasks"])

            if task not in seen_tasks:
                episodes.append(episode)
                seen_tasks.add(task)

            if len(episodes) == 3:
                break

    if len(episodes) < 3:
        raise RuntimeError("서로 다른 작업 3개를 찾지 못했어.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = root / "runs" / f"libero_samples_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    print("SigLIP 가중치 로드 중...", flush=True)
    model = Pi05SigLIP(
        root / "checkpoints/pi05_siglip_fp32.npz", device
    ).eval()

    records = []

    for task_number, episode in enumerate(episodes):
        episode_index = episode["episode_index"]
        chunk_size = info.get("chunks_size", 1000)

        relative_path = info["data_path"].format(
            episode_chunk=episode_index // chunk_size,
            episode_index=episode_index,
        )

        # 에피소드 하나의 베이스 카메라 열만 읽음
        table = pq.read_table(
            dataset / relative_path, columns=["image"]
        )
        length = table.num_rows

        if length < 3:
            raise RuntimeError(f"에피소드 {episode_index}가 너무 짧아.")

        frames = [0, length // 2, length - 1]

        # 3열 비교 × 3개 시점
        sheet = Image.new("RGB", (672, 772), "white")
        draw = ImageDraw.Draw(sheet)

        for stage_number, frame in enumerate(frames):
            print(
                f"작업 {task_number + 1}/3, "
                f"시점 {stage_number + 1}/3: "
                f"episode={episode_index}, frame={frame}",
                flush=True,
            )

            record = table.column("image")[frame].as_py()
            image = read_image(record, dataset).resize(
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

            tokens, attention, key = model(
                tensor, capture_layer=-1
            )
            compressed, details = compress_tokens(
                tokens, attention, key,
                dominant_count=96,
                contextual_count=32,
            )

            assert tuple(compressed.shape) == (1, 128, 2048)
            assert torch.isfinite(compressed).all().item()
            assert details["group_sizes"].sum().item() == 160

            dominant = (
                details["dominant_indices"][0].cpu().tolist()
            )
            contextual = (
                details["contextual_indices"][0].cpu().tolist()
            )

            selected_panel = show_patches(image, dominant)
            merged_panel = show_patches(
                image, dominant, contextual
            )

            y = stage_number * 248
            draw.text(
                (8, y + 5),
                f"Episode {episode_index}, frame {frame}: original",
                fill="black",
            )
            draw.text((232, y + 5), "Selection: 96", fill="black")
            draw.text(
                (456, y + 5), "96 + 32 contextual anchors",
                fill="black",
            )

            sheet.paste(image, (0, y + 24))
            sheet.paste(selected_panel, (224, y + 24))
            sheet.paste(merged_panel, (448, y + 24))

            records.append({
                "episode_index": episode_index,
                "tasks": episode["tasks"],
                "frame_index": frame,
                "dominant_indices": dominant,
                "contextual_indices": contextual,
                "group_sizes": (
                    details["group_sizes"][0].int().cpu().tolist()
                ),
            })

        draw.text(
            (8, 752),
            "Yellow: dominant | Cyan: anchors, not merged pixels",
            fill="black",
        )
        sheet.save(output_dir / f"episode_{episode_index:06d}.png")

    summary = {
        "camera": "image",
        "capture_layer": -1,
        "preprocessing": "PIL bilinear 224x224; RGB [-1, 1]",
        "samples": records,
    }
    (output_dir / "samples.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n처리 완료")
    print("확인한 이미지 수:", len(records))
    print("결과 폴더:", output_dir)


if __name__ == "__main__":
    main()