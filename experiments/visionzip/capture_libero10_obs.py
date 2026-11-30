import json
import runpy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from libero.libero import benchmark
from openpi_client import image_tools


REPO = Path("/data/intern01/openpi0.5-pruning")
OUTPUT_ROOT = Path("/home/intern01/vla_lab/outputs/visionzip")

TASK_ID = 0
INITIAL_STATE_ID = 0
SEED = 123
SETTLE_STEPS = 10


def main():
    example = runpy.run_path(str(REPO / "examples/libero/main.py"))

    np.random.seed(SEED)
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(TASK_ID)
    initial_states = suite.get_task_init_states(TASK_ID)
    initial_state = initial_states[INITIAL_STATE_ID]

    print("suite: libero_10", flush=True)
    print("task:", task.language, flush=True)
    print("초기상태 ID:", INITIAL_STATE_ID, flush=True)

    env, prompt = example["_get_libero_env"](task, 256, SEED)
    try:
        env.reset()
        obs = env.set_init_state(initial_state)

        for _ in range(SETTLE_STEPS):
            obs, _, done, _ = env.step(example["LIBERO_DUMMY_ACTION"])
            if done:
                raise RuntimeError("초기 안정화 중 에피소드가 종료됐습니다.")

        def camera(key):
            rotated = np.ascontiguousarray(obs[key][::-1, ::-1])
            resized = image_tools.resize_with_pad(rotated, 224, 224)
            return image_tools.convert_to_uint8(resized)

        base_image = camera("agentview_image")
        wrist_image = camera("robot0_eye_in_hand_image")
        state = np.concatenate((
            obs["robot0_eef_pos"],
            example["_quat2axisangle"](obs["robot0_eef_quat"].copy()),
            obs["robot0_gripper_qpos"],
        ))

        for image in (base_image, wrist_image):
            if image.shape != (224, 224, 3) or image.dtype != np.uint8:
                raise RuntimeError(
                    f"이미지 형식 오류: {image.shape}, {image.dtype}"
                )
        if state.shape != (8,) or not np.isfinite(state).all():
            raise RuntimeError(f"로봇 상태 오류: {state}")

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        out = OUTPUT_ROOT / f"libero10_task0_init0_{stamp}"
        out.mkdir(parents=True, exist_ok=False)

        payload = {
            "observation/image": base_image,
            "observation/wrist_image": wrist_image,
            "observation/state": state,
            "prompt": np.asarray(prompt),
            "raw/agentview_image": np.asarray(obs["agentview_image"]),
            "raw/robot0_eye_in_hand_image": np.asarray(
                obs["robot0_eye_in_hand_image"]
            ),
            "sim_initial_state": np.asarray(initial_state),
        }
        np.savez_compressed(out / "observation.npz", **payload)

        Image.fromarray(base_image).save(out / "base_224.png")
        Image.fromarray(wrist_image).save(out / "wrist_224.png")

        metadata = {
            "suite": "libero_10",
            "task_id": TASK_ID,
            "initial_state_id": INITIAL_STATE_ID,
            "seed": SEED,
            "settle_steps": SETTLE_STEPS,
            "prompt": prompt,
            "image_processing": "rotate180_then_resize_with_pad_224",
            "state_components": [
                "eef_position_3",
                "eef_axis_angle_3",
                "gripper_qpos_2",
            ],
            "state_dtype": str(state.dtype),
        }
        (out / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print("prompt:", prompt)
        print("base:", base_image.shape, base_image.dtype)
        print("wrist:", wrist_image.shape, wrist_image.dtype)
        print("state:", state.shape, state.dtype, state.tolist())
        print("저장 완료:", out, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()