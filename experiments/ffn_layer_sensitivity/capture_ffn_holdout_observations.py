"""새 초기상태 1·2·3에서 LIBERO-10 관측을 수집한다."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
import subprocess

UUID = "GPU-4c59f2ca-aca6-62ba-c50a-b4e9c716ba96"
REPO = Path("/data/intern01/openpi0.5-pruning")

# 시뮬레이터는 CPU에서 실행한다.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"
os.environ["OMP_NUM_THREADS"] = "2"


def write_json(path, obj):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--initial-state-id",
        required=True,
        type=int,
        choices=[1, 2, 3],
    )
    args = parser.parse_args()

    occupied = subprocess.check_output(
        [
            "nvidia-smi",
            "-i", UUID,
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        universal_newlines=True,
    ).strip()

    if occupied:
        raise RuntimeError(
            "T400에서 다른 연산이 실행 중입니다. 기존 프로세스는 종료하지 않았습니다."
        )

    import numpy as np
    from libero.libero import benchmark
    from openpi_client import image_tools

    example = runpy.run_path(str(REPO / "examples/libero/main.py"))
    suite = benchmark.get_benchmark_dict()["libero_10"]()

    if suite.n_tasks != 10:
        raise RuntimeError("LIBERO-10의 작업 수가 10개가 아닙니다.")

    # 기존 폴더가 있으면 중단하여 덮어쓰기를 막는다.
    args.output_dir.mkdir(parents=True, exist_ok=False)

    manifest = {
        "status": "running",
        "suite": "libero_10",
        "initial_state_id": args.initial_state_id,
        "sim_seed": 123,
        "settle_steps": 10,
        "sampling": "initial states only, not policy rollout observations",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "observations": [],
    }

    manifest_path = args.output_dir / "manifest.json"
    write_json(manifest_path, manifest)

    try:
        for task_id in range(10):
            np.random.seed(123)
            task = suite.get_task(task_id)
            states = suite.get_task_init_states(task_id)

            if args.initial_state_id >= len(states):
                raise RuntimeError(
                    "작업 %d에 초기상태 %d가 없습니다."
                    % (task_id, args.initial_state_id)
                )

            env = None
            try:
                env, prompt = example["_get_libero_env"](task, 256, 123)
                env.reset()
                obs = env.set_init_state(states[args.initial_state_id])

                # 기존 수집 조건과 동일하게 10스텝 안정화한다.
                for _ in range(10):
                    obs, _, done, _ = env.step(
                        example["LIBERO_DUMMY_ACTION"]
                    )
                    if done:
                        raise RuntimeError("안정화 도중 에피소드가 종료됐습니다.")

                def camera(key):
                    image = np.ascontiguousarray(obs[key][::-1, ::-1])
                    return image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(image, 224, 224)
                    )

                base = camera("agentview_image")
                wrist = camera("robot0_eye_in_hand_image")

                state = np.concatenate(
                    (
                        obs["robot0_eef_pos"],
                        example["_quat2axisangle"](
                            obs["robot0_eef_quat"].copy()
                        ),
                        obs["robot0_gripper_qpos"],
                    )
                )

                if any(
                    image.shape != (224, 224, 3)
                    or image.dtype != np.uint8
                    for image in (base, wrist)
                ):
                    raise RuntimeError("카메라 영상의 크기나 자료형이 잘못됐습니다.")

                if state.shape != (8,) or not np.isfinite(state).all():
                    raise RuntimeError("로봇 상태의 크기나 값이 잘못됐습니다.")

                folder = args.output_dir / (
                    "task_%02d_init%d" % (task_id, args.initial_state_id)
                )
                folder.mkdir(exist_ok=False)
                destination = folder / "observation.npz"

                np.savez_compressed(
                    destination,
                    **{
                        "observation/image": base,
                        "observation/wrist_image": wrist,
                        "observation/state": state,
                        "prompt": np.asarray(prompt),
                        "sim_initial_state": np.asarray(
                            states[args.initial_state_id]
                        ),
                    }
                )

                manifest["observations"].append(
                    {
                        "task_id": task_id,
                        "initial_state_id": args.initial_state_id,
                        "path": str(destination.resolve()),
                        "prompt": prompt,
                    }
                )
                write_json(manifest_path, manifest)

                print(
                    "초기상태 %d: 관측 %d/10 수집 완료 — 작업 %d"
                    % (args.initial_state_id, task_id + 1, task_id),
                    flush=True,
                )
            finally:
                if env is not None:
                    env.close()

        manifest["status"] = "completed"

    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = "%s: %s" % (type(exc).__name__, exc)
        raise

    finally:
        write_json(manifest_path, manifest)

    print("관측 목록 저장:", manifest_path, flush=True)


if __name__ == "__main__":
    main()