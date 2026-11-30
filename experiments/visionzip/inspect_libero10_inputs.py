from pathlib import Path

import numpy as np
import sentencepiece as spm

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.policies.libero_policy import LiberoInputs
from openpi.shared import normalize


OBS_PATH = Path(
    "/home/intern01/vla_lab/outputs/visionzip/"
    "libero10_task0_init0_20261130T133739_824163Z/observation.npz"
)
STATS_DIR = Path(
    "/data/intern01/checkpoints/pi05_libero_bf16/"
    "assets/physical-intelligence/libero"
)
TOKENIZER_PATH = Path(
    "/home/intern01/.cache/openpi/big_vision/paligemma_tokenizer.model"
)


class LocalTokenizer(PaligemmaTokenizer):
    def __init__(self, path, max_len):
        self._max_len = max_len
        self._tokenizer = spm.SentencePieceProcessor(model_file=str(path))


def main():
    config = Pi0Config(
        pi05=True,
        action_dim=32,
        action_horizon=10,
        discrete_state_input=True,
    )
    tokenizer = LocalTokenizer(TOKENIZER_PATH, config.max_token_len)
    norm_stats = normalize.load(STATS_DIR)

    with np.load(OBS_PATH, allow_pickle=False) as saved:
        data = {
            key: saved[key].copy()
            for key in (
                "observation/image",
                "observation/wrist_image",
                "observation/state",
            )
        }
        data["prompt"] = saved["prompt"].item()

    pipeline = [
        transforms.InjectDefaultPrompt(None),
        LiberoInputs(model_type=config.model_type),
        transforms.Normalize(norm_stats, use_quantiles=True),
        transforms.InjectDefaultPrompt(None),
        transforms.ResizeImages(224, 224),
        transforms.TokenizePrompt(
            tokenizer, discrete_state_input=config.discrete_state_input
        ),
        transforms.PadStatesAndActions(config.action_dim),
    ]
    for transform in pipeline:
        data = transform(data)

    tokens = np.asarray(data["tokenized_prompt"])
    mask = np.asarray(data["tokenized_prompt_mask"], dtype=bool)
    valid_indices = np.flatnonzero(mask)
    if valid_indices.size == 0:
        raise RuntimeError("유효 언어 토큰이 없습니다.")
    cutoff = int(valid_indices[-1]) + 1

    assert tokens.shape == mask.shape == (200,)
    assert data["state"].shape == (32,)
    assert np.isfinite(data["state"]).all()

    print("상태 포함 토큰화:", config.discrete_state_input)
    print("정규화: quantile")
    print("패딩 후 state:", data["state"].shape)
    print("정규화된 실제 상태 8개:", data["state"][:8].tolist())

    print("\n카메라:")
    for name, image in data["image"].items():
        print(
            f"  {name}: shape={image.shape}, "
            f"mask={bool(data['image_mask'][name])}"
        )

    print("\n언어 슬롯:", len(tokens))
    print("유효 언어 토큰:", int(mask.sum()))
    print("마지막 True 뒤 제거 시 남는 슬롯:", cutoff)
    print("남는 구간 내부 False:", int((~mask[:cutoff]).sum()))
    print("제거 가능한 뒤쪽 슬롯:", len(tokens) - cutoff)

    decoded = tokenizer._tokenizer.decode(
        tokens[mask].astype(int).tolist()
    )
    print("\n토큰 디코딩:", decoded)

    print("\n실제 2카메라 기준 예상 prefix:")
    for name, image_tokens in [
        ("원본", 512),
        ("선택만", 352),
        ("선택·병합", 384),
    ]:
        print(
            f"  {name}: 이미지 {image_tokens} + "
            f"언어 슬롯 {cutoff} = {image_tokens + cutoff}"
        )
        # 실제 관측에 prefix 입력 정리 적용
    import torch
    from prefix_inputs import prepare_prefix_inputs

    camera_names = list(data["image"])
    images = [
        torch.from_numpy(np.array(data["image"][name], copy=True))
        .permute(2, 0, 1).unsqueeze(0)
        for name in camera_names
    ]
    image_masks = [
        torch.tensor([bool(data["image_mask"][name])])
        for name in camera_names
    ]
    lang_tokens = torch.from_numpy(tokens.copy()).long().unsqueeze(0)
    lang_masks = torch.from_numpy(mask.copy()).bool().unsqueeze(0)

    kept_images, kept_masks, short_tokens, short_masks, details = (
        prepare_prefix_inputs(
            images, image_masks, lang_tokens, lang_masks
        )
    )

    expected_indices = [
        i for i, name in enumerate(camera_names)
        if bool(data["image_mask"][name])
    ]
    assert details["kept_camera_indices"] == expected_indices
    assert len(kept_images) == len(kept_masks) == 2
    assert torch.equal(short_tokens, lang_tokens[:, :cutoff])
    assert torch.equal(short_masks, lang_masks[:, :cutoff])

    for image, image_mask, index in zip(
        kept_images, kept_masks, expected_indices
    ):
        assert torch.equal(image, images[index])
        assert torch.equal(image_mask, image_masks[index])

    print("\n실제 관측 prefix 입력 정리:", details)
    print("남긴 카메라:", [camera_names[i] for i in expected_indices])
    print("이미지·토큰·마스크 보존 검사: PASS")
    return data    

if __name__ == "__main__":
    main()