import csv
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


BASE = Path("/home/intern01/vla_lab")
EXPERIMENT = BASE / "experiments/visionzip"
OUT = BASE / "outputs/visionzip/campaign_init0_3_seed123"

REPO = Path("/data/intern01/openpi0.5-pruning")
EVAL = Path("/data/intern01/libero-eval")
PYTHON = EVAL / ".venv/bin/python"

PREVIOUS = BASE / (
    "outputs/visionzip/rollout_20261130T144226_103771Z"
)
MODES = ("dense", "merge128")
SEED = 123
PORT = 18765
TIME_LIMIT = 24 * 3600


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def log(message):
    print(message, flush=True)
    with (OUT / "runner.log").open("a", encoding="utf-8") as file:
        file.write(message + "\n")


def key(task, init, mode):
    return f"{task}:{init}:{mode}"


def valid_result(path, task, init, mode):
    try:
        result = json.loads(Path(path).read_text())
        expected = {
            "status": "completed",
            "suite": "libero_10",
            "task_id": task,
            "initial_state_id": init,
            "mode": mode,
            "seed": SEED,
            "max_steps": 520,
            "settle_steps": 10,
            "replan_steps": 5,
            "denoise_steps": 10,
            "discrete_state_input": True,
        }
        if any(result.get(name) != value for name, value in expected.items()):
            return None
        if not isinstance(result.get("success"), bool):
            return None
        return result
    except (OSError, ValueError, TypeError):
        return None


def get_result(state, task, init, mode):
    path = state["completed"].get(key(task, init, mode))
    if path is None:
        return None
    return valid_result(path, task, init, mode)


def timing_summary(values):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * 0.95
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    p95 = (
        values[lower]
        + (position - lower) * (values[upper] - values[lower])
    )
    return {
        "count": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p95_ms": p95,
    }


def summarize(state, status):
    rows = []
    paired = []
    completed = 0

    for init in range(4):
        for task in range(10):
            results = {
                mode: get_result(state, task, init, mode)
                for mode in MODES
            }
            pair_complete = all(results.values())
            if pair_complete:
                paired.append((task, init))

            for mode, result in results.items():
                completed += int(result is not None)
                rows.append({
                    "task_id": task,
                    "initial_state_id": init,
                    "mode": mode,
                    "status": "completed" if result else "unfinished",
                    "pair_complete": pair_complete,
                    "success": result["success"] if result else "",
                    "action_steps": result["action_steps"] if result else "",
                    "policy_queries": result["policy_queries"] if result else "",
                    "episode_wall_seconds": (
                        result["episode_wall_seconds"] if result else ""
                    ),
                    "result_path": state["completed"].get(
                        key(task, init, mode), ""
                    ),
                })

    summary = {
        "status": status,
        "target_episodes": 80,
        "completed_episodes": completed,
        "completed_pairs": len(paired),
        "comparison_scope": "completed_pairs_only",
        "attempts": state["attempts"],
        "modes": {},
        "tasks": {},
    }

    for mode in MODES:
        results = [
            get_result(state, task, init, mode)
            for task, init in paired
        ]
        successes = sum(result["success"] for result in results)
        latencies = []

        for task, init in paired:
            result_path = Path(
                state["completed"][key(task, init, mode)]
            )
            query_path = result_path.with_name(f"{mode}_queries.jsonl")
            with query_path.open(encoding="utf-8") as file:
                for line in file:
                    record = json.loads(line)
                    latencies.append(float(record["policy_infer_ms"]))

        summary["modes"][mode] = {
            "evaluated": len(results),
            "successes": successes,
            "success_rate_percent": (
                100 * successes / len(results) if results else None
            ),
            "policy_infer_timing": timing_summary(latencies),
        }

        for task in range(10):
            task_results = [
                get_result(state, task, init, mode)
                for paired_task, init in paired
                if paired_task == task
            ]
            summary["tasks"].setdefault(str(task), {})[mode] = {
                "evaluated": len(task_results),
                "successes": sum(r["success"] for r in task_results),
            }

    write_json(OUT / "summary.json", summary)
    with (OUT / "episodes.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    return summary


def run_one(state, task, init, mode, deadline):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "LIBERO_CONFIG_PATH": str(EVAL / "config"),
        "MUJOCO_GL": "osmesa",
        "PYOPENGL_PLATFORM": "osmesa",
        "PYTHONPATH": (
            f"{REPO}/third_party/libero:"
            f"{REPO}/packages/openpi-client/src"
        ),
    })
    library = str(EVAL / "osmesa/usr/lib/x86_64-linux-gnu")
    env["LD_LIBRARY_PATH"] = library + (
        ":" + env["LD_LIBRARY_PATH"]
        if env.get("LD_LIBRARY_PATH") else ""
    )

    for retry in range(2):
        remaining = deadline - time.monotonic()
        if remaining < 30:
            return False

        attempt_id = len(state["attempts"]) + 1
        stdout_path = OUT / f"attempt_{attempt_id:04d}.log"
        command = [
            str(PYTHON), "-u", str(EXPERIMENT / "rollout_visionzip.py"),
            "--task-id", str(task),
            "--init-id", str(init),
            "--seed", str(SEED),
            "--port", str(PORT),
            "--modes", mode,
        ]
        log(
            f"실행: task={task}, init={init}, mode={mode}, "
            f"시도={retry + 1}/2"
        )

        error = None
        returncode = None
        try:
            with stdout_path.open("w", encoding="utf-8") as file:
                process = subprocess.run(
                    command,
                    cwd=str(REPO),
                    env=env,
                    stdout=file,
                    stderr=subprocess.STDOUT,
                    timeout=min(3600, remaining - 10),
                )
                returncode = process.returncode
        except subprocess.TimeoutExpired:
            error = "실행 시간 제한 초과"

        candidate = None
        for line in stdout_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if line.startswith("결과 폴더:"):
                folder = Path(line.split(":", 1)[1].strip())
                candidate = folder / f"{mode}_result.json"

        result = (
            valid_result(candidate, task, init, mode)
            if candidate else None
        )

        state["attempts"].append({
            "task_id": task,
            "initial_state_id": init,
            "mode": mode,
            "returncode": returncode,
            "error": error,
            "log_path": str(stdout_path),
            "completed": result is not None,
        })

        if result is not None:
            state["completed"][key(task, init, mode)] = str(candidate)

        write_json(OUT / "state.json", state)

        if result is not None:
            log(
                f"완료: task={task}, init={init}, mode={mode}, "
                f"성공={result['success']}, "
                f"스텝={result['action_steps']}"
            )
            return True

        log(f"실행 오류 기록: {stdout_path}")

    return False


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    state_path = OUT / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        state = {"completed": {}, "attempts": []}

    # 앞서 완료한 task0·초기상태0의 두 결과 재사용
    for mode in MODES:
        path = PREVIOUS / f"{mode}_result.json"
        if valid_result(path, 0, 0, mode):
            state["completed"].setdefault(key(0, 0, mode), str(path))

    write_json(state_path, state)
    summary = summarize(state, "starting")
    log(
        f"목표 80회 / 완료 {summary['completed_episodes']}회 / "
        f"남음 {80 - summary['completed_episodes']}회"
    )

    # 서버가 응답하는지 확인한 뒤 평가 시작
    with urllib.request.urlopen(
        f"http://127.0.0.1:{PORT}/healthz", timeout=5
    ) as response:
        if response.status != 200:
            raise RuntimeError("정책 서버 상태 확인에 실패했습니다.")

    deadline = time.monotonic() + TIME_LIMIT
    status = "finished"

    try:
        for init in range(4):
            for task in range(10):
                missing = [
                    mode for mode in MODES
                    if get_result(state, task, init, mode) is None
                ]
                if not missing:
                    continue

                # 새 쌍을 시작하기 전 종료 여유 확보
                if deadline - time.monotonic() < 45 * 60:
                    status = "time_limit"
                    return

                # 실행 순서가 한 조건에만 유리하지 않도록 교대
                if (task + init) % 2:
                    missing.reverse()

                for mode in missing:
                    run_one(state, task, init, mode, deadline)
                summary = summarize(state, "running")
                log(
                    f"누적 완료: {summary['completed_episodes']}/80회, "
                    f"완료 쌍: {summary['completed_pairs']}/40"
                )
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        summary = summarize(state, status)
        if summary["completed_episodes"] == 80:
            summary["status"] = "completed"
            write_json(OUT / "summary.json", summary)

        log(
            f"실행 종료: {summary['status']}, "
            f"완료={summary['completed_episodes']}/80회"
        )
        log(f"결과 폴더: {OUT}")


if __name__ == "__main__":
    main()