"""고정된 expert FFN 마스크를 새로운 초기 관측에서 검증한다."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

UUID = "GPU-4c59f2ca-aca6-62ba-c50a-b4e9c716ba96"
os.environ["CUDA_VISIBLE_DEVICES"] = UUID

LAB = Path("/home/intern01/vla_lab")
CODE = LAB / "experiments/ffn_layer_sensitivity"
SOURCE = Path("/data/intern01/openpi0.5-pruning")
OBSERVATIONS = LAB / (
    "outputs/ffn_layer_sensitivity/"
    "holdout_initial_observations_Nm3Php"
)
ALLOCATION = LAB / (
    "outputs/ffn_layer_sensitivity/"
    "expert_allocation_20261201T103513_835001Z"
)
SEEDS = [123, 456, 789]
CONDITIONS = ("uniform", "adaptive")
METRICS = (
    "executed5_rmse",
    "executed5_position_mae",
    "executed5_rotation_mae",
    "executed5_gripper_mae",
    "all10_rmse",
    "all10_max_abs",
)

sys.path[:0] = [
    str(CODE),
    str(SOURCE / "src"),
    str(SOURCE / "packages/openpi-client/src"),
]

import compare_expert_allocation as original
import pilot_layer_sensitivity as pilot


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_summary(report, np):
    summary = {
        "status": report["status"],
        "observations": 30,
        "cases": report["completed_cases"],
        "budget": report["hypothetical_removed_parameters"],
        "conditions": {},
        "paired": {},
        "groups": {},
        "note": "",
    }
    summary["note"] = (
        "배분 선정에 사용하지 않은 새 초기 관측 검증. "
        "동일 작업의 관측 30개를 seed 3개로 반복한 90개 조합이며, "
        "성공률·물리적 프루닝 속도 측정이 아님."
    )

    for condition in CONDITIONS:
        rows = [
            row for row in report["rows"]
            if row["condition"] == condition
        ]
        summary["conditions"][condition] = {}
        for metric in METRICS:
            values = np.asarray([row[metric] for row in rows])
            summary["conditions"][condition][metric] = {
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "p95": float(np.percentile(values, 95)),
                "max": float(values.max()),
            }

    indexed = {
        (r["task_id"], r["initial_state_id"],
         r["noise_seed"], r["condition"]): r
        for r in report["rows"]
    }

    for metric in METRICS:
        differences = []
        worse_cases = []
        for case in report["cases"]:
            key = (
                case["task_id"],
                case["initial_state_id"],
                case["noise_seed"],
            )
            uniform = indexed[key + ("uniform",)][metric]
            adaptive = indexed[key + ("adaptive",)][metric]
            differences.append(adaptive - uniform)
            if adaptive > uniform:
                worse_cases.append({
                    "task_id": key[0],
                    "initial_state_id": key[1],
                    "noise_seed": key[2],
                    "uniform": uniform,
                    "adaptive": adaptive,
                })

        differences = np.asarray(differences)
        summary["paired"][metric] = {
            "mean_adaptive_minus_uniform": float(differences.mean()),
            "lower_error_cases": int((differences < 0).sum()),
            "higher_error_cases": int((differences > 0).sum()),
            "equal_cases": int((differences == 0).sum()),
            "worse_cases": worse_cases,
        }

    for field in ("task_id", "initial_state_id", "noise_seed"):
        summary["groups"][field] = {}
        for value in sorted({r[field] for r in report["rows"]}):
            group = {}
            for condition in CONDITIONS:
                rows = [
                    r for r in report["rows"]
                    if r[field] == value and r["condition"] == condition
                ]
                group[condition] = {
                    metric: float(np.mean([r[metric] for r in rows]))
                    for metric in METRICS
                }
            summary["groups"][field][str(value)] = group

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()

    import numpy as np

    old_report = read_json(ALLOCATION / "allocation_report.json")
    if (
        old_report["status"] != "completed"
        or old_report["completed_cases"] != 30
        or old_report["language_condition"] != "original_dense"
        or old_report["visionzip_mode"] != "dense"
    ):
        raise RuntimeError("기존 배분 비교 결과의 조건이 예상과 다릅니다.")

    masks_path = ALLOCATION / "masks.json"
    specs = read_json(masks_path)

    # 채널을 다시 선정하지 않고 저장된 인덱스만 사용한다.
    for condition in CONDITIONS:
        layers = specs[condition]
        if len(layers) != 18:
            raise RuntimeError("저장된 마스크의 레이어 수가 다릅니다.")
        if {x["layer"] for x in layers} != set(range(18)):
            raise RuntimeError("레이어 번호가 누락되거나 중복됐습니다.")

        for item in layers:
            layer = item["layer"]
            expected = (
                614 if condition == "uniform"
                else 410 if layer in (0, 17)
                else 665 if layer in (1, 2, 3, 4, 5, 6, 8, 10)
                else 614
            )
            indices = item["removed_indices"]
            if (
                item["removed_channels"] != expected
                or len(indices) != expected
                or len(set(indices)) != expected
                or any(type(i) is not int or not 0 <= i < 4096
                       for i in indices)
            ):
                raise RuntimeError("저장된 마스크 인덱스가 잘못됐습니다.")

    entries = []
    for init_id in (1, 2, 3):
        manifest = read_json(
            OBSERVATIONS / ("init_%d" % init_id) / "manifest.json"
        )
        if (
            manifest["status"] != "completed"
            or manifest["initial_state_id"] != init_id
            or manifest["sim_seed"] != 123
            or manifest["settle_steps"] != 10
            or len(manifest["observations"]) != 10
            or {e["task_id"] for e in manifest["observations"]}
            != set(range(10))
        ):
            raise RuntimeError("관측 조건이 예상과 다릅니다.")

        for entry in manifest["observations"]:
            if entry["initial_state_id"] != init_id:
                raise RuntimeError("관측의 초기상태 번호가 다릅니다.")
            path = Path(entry["path"])
            with np.load(path, allow_pickle=False) as saved:
                for key in ("observation/image", "observation/wrist_image"):
                    if saved[key].shape != (224, 224, 3):
                        raise RuntimeError("영상 크기가 다릅니다.")
                    if saved[key].dtype != np.uint8:
                        raise RuntimeError("영상 자료형이 다릅니다.")
                state = saved["observation/state"]
                if state.shape != (8,) or not np.isfinite(state).all():
                    raise RuntimeError("로봇 상태가 잘못됐습니다.")
                if saved["prompt"].item() != entry["prompt"]:
                    raise RuntimeError("작업 지시문이 다릅니다.")
            entries.append({**entry, "sha256": sha256(path)})

    if len(entries) != 30:
        raise RuntimeError("새 관측 수가 30개가 아닙니다.")

    checks = pilot.preflight(
        SimpleNamespace(observation=Path(entries[0]["path"]))
    )
    print("자원·환경 검사 결과:", flush=True)
    print(json.dumps(checks, ensure_ascii=False, indent=2), flush=True)
    print("새 관측 30개와 고정 마스크 검사 통과", flush=True)

    if not checks["ready"]:
        raise SystemExit("실행 조건이 충족되지 않아 중단합니다.")
    if args.check_only:
        print("사전 검사 완료. 모델은 로드하지 않았습니다.", flush=True)
        return 0

    sys.path.insert(0, str(LAB / "experiments/visionzip"))
    import serve_visionzip as existing
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("허용된 GPU 한 개만 보여야 합니다.")
    if "T400" not in torch.cuda.get_device_name(0):
        raise RuntimeError("현재 보이는 GPU가 T400이 아닙니다.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = LAB / "outputs/ffn_layer_sensitivity" / (
        "expert_holdout_" + stamp
    )
    out.mkdir(parents=True, exist_ok=False)

    report = {
        "status": "running",
        "planned_cases": 90,
        "completed_cases": 0,
        "observation_count": 30,
        "observations": entries,
        "source_allocation": str(ALLOCATION),
        "source_masks_sha256": sha256(masks_path),
        "language_condition": "original_dense",
        "visionzip_mode": "dense",
        "expert_conditions": list(CONDITIONS),
        "noise_seeds": SEEDS,
        "denoise_steps": 10,
        "preflight": checks,
        "rows": [],
        "cases": [],
        "script_sha256": sha256(Path(__file__)),
        "reused_comparison_script_sha256": sha256(
            Path(original.__file__)
        ),
        "limitations": [
            "새 초기 관측만 평가하며 동작 중간 관측은 포함하지 않음",
            "성공률 평가가 아닌 원본 정책과의 행동 오차 비교",
            "임시 마스킹이며 실제 구조 축소·속도 개선 측정이 아님",
            "동일 관측의 noise 반복을 독립 관측으로 취급하지 않음",
            "종합 RMSE에는 서로 다른 단위와 척도가 섞여 있음",
        ],
    }

    runtime = None
    started = perf_counter()
    print("결과 저장 경로:", out, flush=True)
    original.write_json(out / "holdout_report.json", report)

    try:
        with torch.inference_mode():
            print("원본 모델을 한 번 로드합니다.", flush=True)
            model, policy, runtime = original.build_model_policy(
                existing, pilot.CHECKPOINT
            )
            layers = model.paligemma_with_expert.gemma_expert.model.layers
            if len(layers) != 18:
                raise RuntimeError("expert 레이어 수가 다릅니다.")

            plans = {condition: [] for condition in CONDITIONS}
            budgets = {condition: 0 for condition in CONDITIONS}

            for condition in CONDITIONS:
                for item in sorted(specs[condition], key=lambda x: x["layer"]):
                    mlp = layers[item["layer"]].mlp
                    gate, up, down = (
                        mlp.gate_proj, mlp.up_proj, mlp.down_proj
                    )
                    shape = (
                        gate.in_features, gate.out_features,
                        up.in_features, up.out_features,
                        down.in_features, down.out_features,
                    )
                    if shape != (1024, 4096, 1024, 4096, 4096, 1024):
                        raise RuntimeError("expert FFN 크기가 다릅니다.")

                    indices = torch.tensor(
                        item["removed_indices"],
                        dtype=torch.long,
                        device=down.weight.device,
                    )
                    plans[condition].append((down, indices))
                    per_channel = (
                        gate.in_features + up.in_features + down.out_features
                        + int(gate.bias is not None)
                        + int(up.bias is not None)
                    )
                    budgets[condition] += len(indices) * per_channel

            if budgets != {"uniform": 33951744, "adaptive": 33951744}:
                raise RuntimeError("제거 파라미터 예산이 다릅니다.")
            if budgets != old_report["hypothetical_removed_parameters"]:
                raise RuntimeError("기존 실험의 제거 예산과 다릅니다.")

            report["hypothetical_removed_parameters"] = budgets
            original.write_json(out / "masks.json", specs)
            print("두 후보의 동일 제거 예산:", budgets, flush=True)

            warmed = False
            for entry in entries:
                path = Path(entry["path"])
                if sha256(path) != entry["sha256"]:
                    raise RuntimeError("검사 이후 관측 파일이 변경됐습니다.")

                with np.load(path, allow_pickle=False) as saved:
                    raw = {
                        key: saved[key].copy()
                        for key in (
                            "observation/image",
                            "observation/wrist_image",
                            "observation/state",
                        )
                    }
                    raw["prompt"] = saved["prompt"].item()

                for seed in SEEDS:
                    case_id = "task_%02d_init%d_seed%d" % (
                        entry["task_id"], entry["initial_state_id"], seed
                    )
                    noise = torch.randn(
                        (10, 32),
                        generator=torch.Generator(device="cpu").manual_seed(seed),
                    ).numpy()

                    def infer():
                        request = {
                            key: value.copy()
                            if isinstance(value, np.ndarray) else value
                            for key, value in raw.items()
                        }
                        torch.cuda.synchronize()
                        start = perf_counter()
                        actions = np.asarray(
                            policy.infer(request, noise=noise.copy())["actions"],
                            dtype=np.float64,
                        )
                        torch.cuda.synchronize()
                        if actions.shape != (10, 7) or not np.isfinite(actions).all():
                            raise RuntimeError("출력 행동의 크기나 값이 잘못됐습니다.")
                        return actions.copy(), perf_counter() - start

                    if not warmed:
                        infer()
                        warmed = True

                    baseline, _ = infer()
                    repeat, _ = infer()
                    if not np.allclose(baseline, repeat, atol=1e-6, rtol=1e-5):
                        raise RuntimeError("원본 행동의 반복 출력이 다릅니다.")

                    case = {
                        "task_id": entry["task_id"],
                        "initial_state_id": entry["initial_state_id"],
                        "noise_seed": seed,
                        "dense_repeat_max_abs": float(
                            np.abs(baseline - repeat).max()
                        ),
                    }
                    arrays = {"baseline": baseline, "noise": noise}
                    order = (
                        CONDITIONS if report["completed_cases"] % 2 == 0
                        else tuple(reversed(CONDITIONS))
                    )

                    for condition in order:
                        with original.masked_expert(plans[condition]) as calls:
                            actions, seconds = infer()
                        if calls != [10] * 18:
                            raise RuntimeError("마스킹 hook 호출 횟수가 다릅니다.")

                        row = {
                            "task_id": entry["task_id"],
                            "initial_state_id": entry["initial_state_id"],
                            "noise_seed": seed,
                            "condition": condition,
                            **original.metrics(actions, baseline, np),
                            "masked_seconds_not_speedup": seconds,
                        }
                        arrays[condition] = actions

                        restored, _ = infer()
                        case[condition + "_after_unmask_max_abs"] = float(
                            np.abs(restored - baseline).max()
                        )
                        if not np.allclose(
                            restored, baseline, atol=1e-6, rtol=1e-5
                        ):
                            raise RuntimeError("마스크 해제 후 원본 출력이 복원되지 않았습니다.")

                        report["rows"].append(row)
                        print(json.dumps(row, ensure_ascii=False), flush=True)

                    np.savez_compressed(out / (case_id + ".npz"), **arrays)
                    report["cases"].append(case)
                    report["completed_cases"] += 1
                    report["elapsed_seconds"] = perf_counter() - started
                    original.write_json(out / "holdout_report.json", report)
                    print(
                        "진행: %d/90 조합 완료" % report["completed_cases"],
                        flush=True,
                    )

            report["status"] = "completed"
            summary = make_summary(report, np)
            original.write_json(out / "holdout_summary.json", summary)

    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
        raise

    finally:
        try:
            if runtime is not None:
                runtime.close()
        finally:
            report["elapsed_seconds"] = perf_counter() - started
            original.write_json(out / "holdout_report.json", report)

    print("검증 완료: 90/90 조합", flush=True)
    print("결과 저장 경로:", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())