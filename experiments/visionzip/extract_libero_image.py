from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


def main():
    dataset = Path(
        "/data/intern01/cache/huggingface/lerobot/"
        "physical-intelligence/libero"
    )

    # 파일명 순서로 첫 번째 에피소드 선택
    episode = next(
        iter(sorted((dataset / "data").glob("chunk-*/*.parquet"))),
        None,
    )
    if episode is None:
        raise FileNotFoundError("에피소드 Parquet 파일을 찾지 못했어.")

    output = Path.home() / "vla_lab/data/libero_base_frame.png"
    if output.exists():
        raise FileExistsError(f"이미 저장된 파일이 있어: {output}")

    # image 열의 첫 번째 행 그룹만 읽기
    parquet = pq.ParquetFile(episode)
    table = parquet.read_row_group(0, columns=["image"])

    if table.num_rows == 0:
        raise RuntimeError("첫 번째 행 그룹에 이미지가 없어.")

    record = table.column("image")[0].as_py()

    # 데이터에 이미지 바이트가 직접 들어 있는 경우
    if isinstance(record, dict):
        image_bytes = record.get("bytes")
        image_path = record.get("path")

        if image_bytes is not None:
            source = BytesIO(image_bytes)
        elif image_path:
            source = Path(image_path)
            if not source.is_absolute():
                source = dataset / source
            if not source.is_file():
                raise FileNotFoundError(
                    f"이미지 경로를 추가 확인해야 해: {source}"
                )
        else:
            raise ValueError(
                f"이미지 항목에 bytes나 path가 없어: {record.keys()}"
            )
    elif isinstance(record, bytes):
        source = BytesIO(record)
    else:
        raise TypeError(
            f"예상과 다른 이미지 저장 형식이야: {type(record).__name__}"
        )

    with Image.open(source) as original:
        image = original.convert("RGB")

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)

    print("사용한 에피소드:", episode)
    print("사용한 카메라: image (베이스)")
    print("사용한 프레임: 0")
    print("이미지 크기:", image.size)
    print("저장 위치:", output)


if __name__ == "__main__":
    main()