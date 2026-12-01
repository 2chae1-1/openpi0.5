"""Capture LIBERO-10 initial observations only; run in the Python 3.8 simulator env."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
import subprocess

UUID = "GPU-4c59f2ca-aca6-62ba-c50a-b4e9c716ba96"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"
os.environ["OMP_NUM_THREADS"] = "2"
REPO = Path("/data/intern01/openpi0.5-pruning")


def write_json(path, obj):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    occupied = subprocess.check_output([
        "nvidia-smi", "-i", UUID, "--query-compute-apps=pid", "--format=csv,noheader"
    ], universal_newlines=True).strip()
    if occupied:
        raise RuntimeError("T400 is occupied. No process was stopped.")
    import numpy as np
    from libero.libero import benchmark
    from openpi_client import image_tools

    example = runpy.run_path(str(REPO / "examples/libero/main.py"))
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    if suite.n_tasks != 10:
        raise RuntimeError("Expected LIBERO-10 with 10 tasks")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "suite": "libero_10", "initial_state_id": 0,
                "sim_seed": 123, "settle_steps": 10,
                "sampling": "initial states only, not policy rollout observations",
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "observations": []}
    path = args.output_dir / "manifest.json"
    write_json(path, manifest)
    try:
        for task_id in range(10):
            np.random.seed(123)
            task = suite.get_task(task_id)
            states = suite.get_task_init_states(task_id)
            env = None
            try:
                env, prompt = example["_get_libero_env"](task, 256, 123)
                env.reset()
                obs = env.set_init_state(states[0])
                for _ in range(10):
                    obs, _, done, _ = env.step(example["LIBERO_DUMMY_ACTION"])
                    if done:
                        raise RuntimeError("Episode ended during settling")

                def camera(key):
                    image = np.ascontiguousarray(obs[key][::-1, ::-1])
                    return image_tools.convert_to_uint8(image_tools.resize_with_pad(image, 224, 224))

                base = camera("agentview_image")
                wrist = camera("robot0_eye_in_hand_image")
                state = np.concatenate((obs["robot0_eef_pos"],
                                        example["_quat2axisangle"](obs["robot0_eef_quat"].copy()),
                                        obs["robot0_gripper_qpos"]))
                if any(a.shape != (224, 224, 3) or a.dtype != np.uint8 for a in (base, wrist)):
                    raise RuntimeError("Invalid image")
                if state.shape != (8,) or not np.isfinite(state).all():
                    raise RuntimeError("Invalid robot state")
                folder = args.output_dir / ("task_%02d_init0" % task_id)
                folder.mkdir(exist_ok=False)
                destination = folder / "observation.npz"
                np.savez_compressed(destination, **{
                    "observation/image": base, "observation/wrist_image": wrist,
                    "observation/state": state, "prompt": np.asarray(prompt),
                    "sim_initial_state": np.asarray(states[0])})
                manifest["observations"].append({"task_id": task_id, "initial_state_id": 0,
                    "path": str(destination.resolve()), "prompt": prompt})
                write_json(path, manifest)
                print("Captured %d/10: %s" % (task_id + 1, prompt), flush=True)
            finally:
                if env is not None:
                    env.close()
        manifest["status"] = "completed"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = "%s: %s" % (type(exc).__name__, exc)
        raise
    finally:
        write_json(path, manifest)
    print("Observation manifest:", path, flush=True)


if __name__ == "__main__":
    main()
