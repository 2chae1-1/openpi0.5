from time import perf_counter
from types import MethodType

import torch

from prefix_inputs import prepare_prefix_inputs
from visionzip import select_dominant_tokens, compress_tokens


class VisionZipPrefix:
    MODES = {"dense": 256, "select96": 96, "merge128": 128}

    def __init__(self, model, mode="dense"):
        self.model = model
        self.root = model.paligemma_with_expert
        self.original_prefix = model.embed_prefix
        self.last_metrics = {}
        self.set_mode(mode)

        @torch.inference_mode()
        def wrapped_prefix(_model, images, masks, tokens, token_masks):
            return self._prefix(images, masks, tokens, token_masks)

        self.wrapper = MethodType(wrapped_prefix, model)
        model.embed_prefix = self.wrapper

    def set_mode(self, mode):
        if mode not in self.MODES:
            raise ValueError(f"지원하지 않는 조건: {mode}")
        self.mode = mode

    def close(self):
        self.model.embed_prefix = self.original_prefix

    def _base_with_attention(self, original_image_embed, image):
        attention_module = (
            self.root.paligemma.model.vision_tower
            .vision_model.encoder.layers[-1].self_attn
        )
        captured = {}
        handles = []

        def request_attention(module, args, kwargs):
            # 마지막 레이어에만 Attention 반환을 요청한다.
            args = list(args)
            kwargs = dict(kwargs)
            if len(args) >= 3:
                args[2] = True
                kwargs.pop("output_attentions", None)
            else:
                kwargs["output_attentions"] = True
            return tuple(args), kwargs

        def capture_key(module, args, output):
            batch, length, _ = output.shape
            captured["key"] = output.reshape(
                batch,
                length,
                attention_module.num_heads,
                attention_module.head_dim,
            ).transpose(1, 2)

        def capture_attention(module, args, output):
            if output[1] is None:
                raise RuntimeError("마지막 레이어 Attention을 얻지 못했습니다.")
            captured["attention"] = output[1]

        try:
            handles.append(
                attention_module.register_forward_pre_hook(
                    request_attention, with_kwargs=True
                )
            )
            handles.append(
                attention_module.k_proj.register_forward_hook(capture_key)
            )
            handles.append(
                attention_module.register_forward_hook(capture_attention)
            )
            features = original_image_embed(image)
        finally:
            for handle in handles:
                handle.remove()

        if features.shape != (1, 256, 2048):
            raise RuntimeError(f"베이스 이미지 토큰 형식 오류: {features.shape}")
        if "attention" not in captured or "key" not in captured:
            raise RuntimeError("Attention 또는 Key 수집에 실패했습니다.")

        start = perf_counter()
        if self.mode == "select96":
            compressed, _, _ = select_dominant_tokens(
                features, captured["attention"], keep_tokens=96
            )
        else:
            compressed, _ = compress_tokens(
                features,
                captured["attention"],
                captured["key"],
                dominant_count=96,
                contextual_count=32,
            )
        compression_ms = (perf_counter() - start) * 1000

        if not torch.isfinite(compressed).all().item():
            raise RuntimeError("압축 토큰에 NaN 또는 Inf가 있습니다.")

        return compressed, compression_ms

    def _prefix(self, images, masks, tokens, token_masks):
        start = perf_counter()
        self.last_metrics = {}

        images, masks, tokens, token_masks, details = (
            prepare_prefix_inputs(images, masks, tokens, token_masks)
        )
        if details["kept_camera_indices"] != [0, 1]:
            raise RuntimeError("베이스·손목 카메라 순서를 확인해야 합니다.")
        if any(image.device.type != "cpu" for image in images):
            raise RuntimeError("이 연결 모듈은 CPU 이미지 인코딩용입니다.")

        original_image_embed = self.root.embed_image
        calls = 0
        image_times = []
        compression_ms = 0.0

        def image_embed(image):
            nonlocal calls, compression_ms
            index = calls
            calls += 1
            image_start = perf_counter()

            if index == 0 and self.mode != "dense":
                features, compression_ms = self._base_with_attention(
                    original_image_embed, image
                )
            else:
                features = original_image_embed(image)

            expected = self.MODES[self.mode] if index == 0 else 256
            if features.shape != (1, expected, 2048):
                raise RuntimeError(
                    f"카메라 {index} 토큰 형식 오류: {features.shape}"
                )
            image_times.append((perf_counter() - image_start) * 1000)
            return features

        self.root.embed_image = image_embed
        try:
            result = self.original_prefix(
                images, masks, tokens, token_masks
            )
        finally:
            self.root.embed_image = original_image_embed

        if calls != 2:
            raise RuntimeError(f"이미지 인코딩 호출 수 오류: {calls}")

        expected_prefix = self.MODES[self.mode] + 256 + tokens.shape[1]
        if result[0].shape != (1, expected_prefix, 2048):
            raise RuntimeError(f"prefix 형식 오류: {result[0].shape}")

        self.last_metrics = {
            "mode": self.mode,
            "encoded_views": calls,
            "base_tokens": self.MODES[self.mode],
            "wrist_tokens": 256,
            "language_slots": tokens.shape[1],
            "prefix_tokens": result[0].shape[1],
            "base_encode_capture_ms": image_times[0] - compression_ms,
            "compression_ms": compression_ms,
            "wrist_encode_ms": image_times[1],
            "prefix_embed_ms": (perf_counter() - start) * 1000,
        }
        return result