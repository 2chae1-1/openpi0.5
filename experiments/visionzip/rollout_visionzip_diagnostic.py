import argparse
import json
import runpy
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from libero.libero import benchmark
from openpi_client import image_tools
from openpi_client.websocket_client_policy import WebsocketClientPolicy


REPO = Path("/data/intern01/openpi0.5-pruning")
MAX_STEPS = 520
SETTLE_STEPS = 10
REPLAN_STEPS = 5


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def describe(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return {
        "count": int(values.size),
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def run_episode(args, mode, suite, example, client, out):
    np.random.seed(args.seed)
    task = suite.get_task(args.task_id)
    states = suite.get_task_init_states(args.task_id)
    if not 0 <= args.init_id < len(states):
        raise ValueError("잘못된 초기상태 번호입니다.")

    result = {
        "mode": mode,
        "suite": "libero_10",
        "task_id": args.task_id,
        "initial_state_id": args.init_id,
        "seed": args.seed,
        "prompt": task.language,
        "max_steps": MAX_STEPS,
        "settle_steps": SETTLE_STEPS,
        "replan_steps": REPLAN_STEPS,
        "denoise_steps": 10,
        "discrete_state_input": True,
        "status": "running",
    }
    result_path = out / f"{mode}_result.json"
    write_json(result_path, result)

    records = []
    start = perf_counter()
    env = None

    try:
        env, prompt = example["_get_libero_env"](task, 256, args.seed)
        env.reset()
        obs = env.set_init_state(states[args.init_id])

        for _ in range(SETTLE_STEPS):
            obs, _, done, _ = env.step(example["LIBERO_DUMMY_ACTION"])
            if done:
                raise RuntimeError("초기 안정화 중 에피소드가 종료됐습니다.")

        def camera(key):
            image = np.ascontiguousarray(obs[key][::-1, ::-1])
            return image_tools.convert_to_uint8(
                image_tools.resize_with_pad(image, 224, 224)
            )

        plan = deque()
        done = False
        queries = 0

        with (out / f"{mode}_queries.jsonl").open(
            "w", encoding="utf-8"
        ) as log:
            for step in range(1, MAX_STEPS + 1):
                if not plan:
                    request = {
                        "observation/image": camera("agentview_image"),
                        "observation/wrist_image": camera(
                            "robot0_eye_in_hand_image"
                        ),
                        "observation/state": np.concatenate((
                            obs["robot0_eef_pos"],
                            example["_quat2axisangle"](
                                obs["robot0_eef_quat"].copy()
                            ),
                            obs["robot0_gripper_qpos"],
                        )),
                        "prompt": prompt,
                        "benchmark_mode": mode,
                        "benchmark_context": {
                            "warmup": False,
                            "run_id": out.name,
                            "task_id": args.task_id,
                            "initial_state_id": args.init_id,
                            "control_step": step,
                            "query_id": queries,
                        },
                    }
                    if queries == 0:
                        request["benchmark_noise_seed"] = args.seed

                    print(
                        f"{mode}: 제어 스텝 {step}/{MAX_STEPS}, "
                        f"요청 {queries + 1}",
                        flush=True,
                    )
                    query_start = perf_counter()
                    response = client.infer(request)
                    roundtrip_ms = (perf_counter() - query_start) * 1000

                    actions = np.asarray(response["actions"])
                    if actions.shape != (10, 7):
                        raise RuntimeError(f"행동 형식 오류: {actions.shape}")
                    if not np.isfinite(actions).all():
                        raise RuntimeError("행동에 NaN 또는 Inf가 있습니다.")

                    metrics = dict(response["benchmark_metrics"])
                    diagnostic_path = out / f"{mode}_query_{queries:04d}.npz"
                    with diagnostic_path.open("xb") as diagnostic_file:
                        np.savez_compressed(
                            diagnostic_file,
                            **{
                                "observation/image": request["observation/image"],
                                "observation/wrist_image": request[
                                    "observation/wrist_image"
                                ],
                                "observation/state": request["observation/state"],
                                "prompt": np.asarray(prompt),
                                "actions": actions,
                                "control_step": np.asarray(step),
                                "query_id": np.asarray(queries),
                                "mode": np.asarray(mode),
                                "task_id": np.asarray(args.task_id),
                                "initial_state_id": np.asarray(args.init_id),
                                "episode_seed": np.asarray(args.seed),
                                "executed_action_limit": np.asarray(REPLAN_STEPS),
                                "benchmark_metrics_json": np.asarray(
                                    json.dumps(metrics, ensure_ascii=False)
                                ),
                            },
                        )
                    expected_base = 256 if mode == "dense" else 128
                    if (
                        metrics["mode"] != mode
                        or metrics["base_tokens"] != expected_base
                        or metrics["wrist_tokens"] != 256
                        or metrics["encoded_views"] != 2
                    ):
                        raise RuntimeError("서버의 실행 조건이 일치하지 않습니다.")

                    record = {
                        **metrics,
                        "client_roundtrip_ms": roundtrip_ms,
                    }
                    records.append(record)
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log.flush()

                    queries += 1
                    plan.extend(actions[:REPLAN_STEPS])

                obs, _, done, _ = env.step(plan.popleft().tolist())
                if done:
                    break

        timing_keys = (
            "policy_infer_ms",
            "sampler_ms",
            "prefix_kv_ms",
            "compression_ms",
            "denoise_ms",
            "client_roundtrip_ms",
        )
        result.update({
            "status": "completed",
            "success": bool(done),
            "action_steps": step,
            "policy_queries": queries,
            "episode_wall_seconds": perf_counter() - start,
            "timing": {
                key: describe([record[key] for record in records])
                for key in timing_keys
            },
        })
        write_json(result_path, result)
        print(
            f"\n{mode}: 성공={bool(done)}, "
            f"스텝={step}, 요청={queries}, "
            f"소요={result['episode_wall_seconds'] / 60:.1f}분",
            flush=True,
        )
        return result

    except Exception as error:
        result.update({
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
            "episode_wall_seconds": perf_counter() - start,
        })
        write_json(result_path, result)
        raise
    finally:
        if env is not None:
            env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()

    client = WebsocketClientPolicy("127.0.0.1", args.port)
    metadata = client.get_server_metadata()
    if metadata.get("experiment") != "visionzip_libero10":
        raise RuntimeError("다른 정책 서버에 연결됐습니다.")
    if (
        metadata.get("discrete_state_input") is not True
        or metadata.get("denoise_steps") != 10
        or not {"dense", "merge128"}.issubset(metadata.get("modes", []))
    ):
        raise RuntimeError("정책 서버 설정이 일치하지 않습니다.")

    example = runpy.run_path(str(REPO / "examples/libero/main.py"))
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    if not 0 <= args.task_id < suite.n_tasks:
        raise ValueError("잘못된 task 번호입니다.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = Path("/home/intern01/vla_lab/outputs/visionzip") / (
        f"diagnostic_{stamp}"
    )
    out.mkdir(parents=True, exist_ok=False)
    print("결과 폴더:", out, flush=True)

    results = []
    for mode in ("dense", "merge128"):
        results.append(
            run_episode(args, mode, suite, example, client, out)
        )
        write_json(out / "summary.json", {
            "results": results,
            "completed_pairs": int(len(results) == 2),
        })

    print("\n===== 두 조건 rollout 완료 =====")
    for result in results:
        timing = result["timing"]["policy_infer_ms"]
        print(
            f"{result['mode']}: 성공={result['success']}, "
            f"평균 추론={timing['mean_ms']:.1f}ms, "
            f"P95={timing['p95_ms']:.1f}ms"
        )
    print("결과 폴더:", out, flush=True)


if __name__ == "__main__":
    main()