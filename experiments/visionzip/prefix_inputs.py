import torch


def prepare_prefix_inputs(
    images,
    image_masks,
    lang_tokens,
    lang_masks,
):
    """
    LIBERO 단일 관측용 입력 정리.

    - 이미지 마스크가 False인 카메라 제외
    - 언어의 마지막 True 뒤 패딩 제거
    - 현재 평가에서는 batch size 1만 지원
    """
    if lang_tokens.ndim != 2 or lang_masks.ndim != 2:
        raise ValueError("언어 토큰과 마스크는 [B, L] 형태여야 해.")

    if lang_tokens.shape != lang_masks.shape:
        raise ValueError("언어 토큰과 마스크 크기가 달라.")

    if lang_tokens.shape[0] != 1:
        raise ValueError("현재 구현은 batch size 1 평가용이야.")

    if len(images) != len(image_masks):
        raise ValueError("이미지와 이미지 마스크 개수가 달라.")

    active_images = []
    active_masks = []
    kept_indices = []

    for index, (image, mask) in enumerate(
        zip(images, image_masks, strict=True)
    ):
        if image.shape[0] != 1 or tuple(mask.shape) != (1,):
            raise ValueError("이미지와 마스크도 batch size 1이어야 해.")

        if bool(mask[0].item()):
            active_images.append(image)
            active_masks.append(mask)
            kept_indices.append(index)

    if len(active_images) != 2:
        raise ValueError(
            f"LIBERO 유효 카메라는 2개여야 해. 현재 {len(active_images)}개."
        )

    # True 개수 대신 마지막 True의 위치를 사용
    valid_positions = torch.nonzero(
        lang_masks[0].bool(), as_tuple=False
    ).flatten()

    if valid_positions.numel() == 0:
        raise ValueError("유효한 언어 토큰이 없어.")

    end = int(valid_positions[-1].item()) + 1

    trimmed_tokens = lang_tokens[:, :end]
    trimmed_masks = lang_masks[:, :end]

    details = {
        "input_views": len(images),
        "encoded_views": len(active_images),
        "kept_camera_indices": kept_indices,
        "language_length_before": lang_tokens.shape[1],
        "language_length_after": end,
    }

    return (
        active_images,
        active_masks,
        trimmed_tokens,
        trimmed_masks,
        details,
    )


def main():
    # 입력 처리만 검사하므로 작은 가짜 이미지로 충분
    images = [torch.zeros(1, 3, 2, 2) for _ in range(3)]
    image_masks = [
        torch.tensor([True]),
        torch.tensor([True]),
        torch.tensor([False]),
    ]

    tokens = torch.tensor([[10, 11, 12, 13, 14]])
    masks = torch.tensor([[True, False, True, False, False]])

    result = prepare_prefix_inputs(
        images, image_masks, tokens, masks
    )
    active_images, _, trimmed_tokens, trimmed_masks, details = result

    assert len(active_images) == 2
    assert details["kept_camera_indices"] == [0, 1]
    assert trimmed_tokens.tolist() == [[10, 11, 12]]
    assert trimmed_masks.tolist() == [[True, False, True]]

    print("이미지:", details["input_views"], "→", details["encoded_views"])
    print("남긴 카메라 위치:", details["kept_camera_indices"])
    print(
        "언어 길이:",
        details["language_length_before"],
        "→",
        details["language_length_after"],
    )
    print("중간 False 유지:", trimmed_masks.tolist())
    print("입력 정리 검사: 통과")


if __name__ == "__main__":
    main()