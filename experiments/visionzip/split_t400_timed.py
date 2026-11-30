import os
import subprocess
from time import perf_counter

import torch
from transformers.cache_utils import DynamicCache

from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks


T400_UUID = "GPU-4c59f2ca-aca6-62ba-c50a-b4e9c716ba96"


def attach_timed_split_sampler(policy, model, prefix_runtime):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != T400_UUID:
        raise RuntimeError("지정된 T400 UUID로 실행해야 합니다.")

    row = subprocess.check_output(
        [
            "nvidia-smi", "-i", "1",
            "--query-gpu=name,uuid,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    name, uuid, free_mib = [item.strip() for item in row.split(",")]

    if "T400" not in name or uuid != T400_UUID:
        raise RuntimeError("물리 GPU 1번의 T400 UUID가 일치하지 않습니다.")
    if int(free_mib) < 2560:
        raise RuntimeError("사용 가능한 VRAM이 2560MiB 미만입니다.")

    gpu = torch.device("cuda:0")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("GPU 한 대만 보여야 합니다.")
    if "T400" not in torch.cuda.get_device_name(gpu):
        raise RuntimeError("PyTorch에서 T400을 확인하지 못했습니다.")

    root = model.paligemma_with_expert
    root.paligemma.language_model.config._attn_implementation = "eager"

    for module in (
        root.gemma_expert.model,
        model.action_in_proj,
        model.time_mlp_in,
        model.time_mlp_out,
        model.action_out_proj,
    ):
        module.to(device=gpu, dtype=torch.float32)

    torch.cuda.synchronize(gpu)
    metrics = {}

    @torch.inference_mode()
    def sample_actions(_device, observation, *, noise, num_steps):
        if num_steps < 1:
            raise ValueError("denoise 횟수는 1 이상이어야 합니다.")

        metrics.clear()
        torch.cuda.synchronize(gpu)
        torch.cuda.reset_peak_memory_stats(gpu)
        start = perf_counter()

        images, masks, tokens, token_mask, state = (
            model._preprocess_observation(observation, train=False)
        )
        preprocess_end = perf_counter()

        # 카메라 제외·언어 패딩 제거·VisionZip은 여기서 적용된다.
        prefix, pad, att = model.embed_prefix(
            images, masks, tokens, token_mask
        )
        embed_end = perf_counter()

        _, cpu_cache = root.forward(
            attention_mask=model._prepare_attention_masks_4d(
                make_att_2d_masks(pad, att)
            ),
            position_ids=torch.cumsum(pad, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[prefix, None],
            use_cache=True,
        )
        kv_end = perf_counter()

        gpu_cache = DynamicCache()
        for layer, (key, value) in enumerate(cpu_cache):
            gpu_cache.update(key.to(gpu), value.to(gpu), layer)

        state = state.to(gpu)
        gpu_pad = pad.to(gpu)
        x = noise.to(gpu, copy=True)
        dt = torch.tensor(
            -1.0 / num_steps, dtype=torch.float32, device=gpu
        )
        t = torch.tensor(1.0, dtype=torch.float32, device=gpu)

        torch.cuda.synchronize(gpu)
        transfer_end = perf_counter()

        for _ in range(num_steps):
            velocity = model.denoise_step(
                state, gpu_pad, gpu_cache, x, t.expand(x.shape[0])
            )
            x = x + dt * velocity
            t += dt

        torch.cuda.synchronize(gpu)
        denoise_end = perf_counter()

        result = x.cpu()
        result_end = perf_counter()

        metrics.update(prefix_runtime.last_metrics)
        metrics.update({
            "model_preprocess_ms": (
                preprocess_end - start
            ) * 1000,
            "prefix_embed_call_ms": (
                embed_end - preprocess_end
            ) * 1000,
            "prefix_kv_ms": (kv_end - embed_end) * 1000,
            "gpu_setup_transfer_ms": (
                transfer_end - kv_end
            ) * 1000,
            "denoise_ms": (denoise_end - transfer_end) * 1000,
            "result_to_cpu_ms": (
                result_end - denoise_end
            ) * 1000,
            "sampler_ms": (result_end - start) * 1000,
            "peak_allocated_mib": (
                torch.cuda.max_memory_allocated(gpu) / 1024**2
            ),
            "denoise_steps": num_steps,
        })
        return result

    policy._sample_actions = sample_actions
    return metrics