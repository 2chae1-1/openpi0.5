"""10 observations x 3 noise seeds x one-layer 15% masks; one resident model.

Forward-only sensitivity screening. Not LIBERO success or physical speedup.
Uses the already-tested pilot runtime without editing it or the source repository.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import pilot_layer_sensitivity as pilot


def write_json(path, obj):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 456, 789])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    dataset = json.loads(args.manifest.read_text(encoding="utf-8"))
    observations = dataset["observations"]
    if dataset["status"] != "completed" or len(observations) != 10:
        raise RuntimeError("A complete 10-observation manifest is required")
    if {x["task_id"] for x in observations} != set(range(10)):
        raise RuntimeError("Expected one observation from each LIBERO-10 task")
    for entry in observations:
        if not Path(entry["path"]).is_file():
            raise FileNotFoundError(entry["path"])
    checks = pilot.preflight(SimpleNamespace(observation=Path(observations[0]["path"])))
    print(json.dumps(checks, ensure_ascii=False, indent=2), flush=True)
    if not checks["ready"]:
        raise RuntimeError("Preflight failed; no model was loaded")

    sys.path.insert(0, str(pilot.LAB / "experiments/visionzip"))
    import serve_visionzip as existing
    import numpy as np
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    if torch.cuda.device_count() != 1 or "T400" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Only the permitted T400 must be visible")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    out = args.output_dir
    case_root = out / "cases"
    case_root.mkdir()
    report = {"status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "fraction": 0.15, "noise_seeds": args.seeds, "observation_count": 10,
              "initial_state_id": 0, "denoise_steps": 10, "discrete_state_input": True,
              "visionzip_mode": "dense", "completed_cases": 0,
              "planned_cases": 10 * len(args.seeds), "preflight": checks,
              "observation_manifest": str(args.manifest),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "observations": [{**x, "sha256": hashlib.sha256(Path(x["path"]).read_bytes()).hexdigest()}
                               for x in observations], "rows": [],
              "limitations": ["Initial observations only, no mid-trajectory states",
                              "Sensitivity is conditional on fraction and channel score",
                              "Mixed-unit action RMSE; also inspect position/rotation/gripper separately",
                              "Not a closed-loop success-rate test or physical-pruning speed benchmark",
                              "Single-layer sensitivities do not predict jointly pruned model error"]}
    runtime = None
    start = perf_counter()
    write_json(out / "report.json", report)
    try:
        with torch.inference_mode():
            print("Loading dense model once...", flush=True)
            config = existing.Pi0Config(
                pi05=True, discrete_state_input=True, action_horizon=10,
                action_dim=32, paligemma_variant="gemma_2b", action_expert_variant="gemma_300m",
                dtype="bfloat16", pytorch_compile_mode=None)
            stats = existing.normalize.load(existing.STATS_DIR)
            tokenizer = existing.LocalTokenizer(existing.TOKENIZER_PATH, config.max_token_len)
            model = existing.PI0Pytorch(config)
            existing.safetensors.torch.load_model(model, str(pilot.CHECKPOINT), strict=True, device="cpu")
            model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
            model.float().eval().requires_grad_(False)
            policy = existing.Policy(
                model,
                transforms=[existing.transforms.InjectDefaultPrompt(None),
                            existing.LiberoInputs(model_type=config.model_type),
                            existing.transforms.Normalize(stats, use_quantiles=True),
                            existing.transforms.ResizeImages(224, 224),
                            existing.transforms.TokenizePrompt(tokenizer, discrete_state_input=True),
                            existing.transforms.PadStatesAndActions(config.action_dim)],
                output_transforms=[existing.transforms.Unnormalize(stats, use_quantiles=True),
                                   existing.LiberoOutputs()],
                sample_kwargs={"num_steps": 10}, is_pytorch=True, pytorch_device="cpu")
            runtime = existing.VisionZipPrefix(model, mode="dense")
            existing.attach_timed_split_sampler(policy, model, runtime)
            root = model.paligemma_with_expert
            groups = {"language": root.paligemma.language_model.layers,
                      "expert": root.gemma_expert.model.layers}
            targets, mask_manifest = [], []
            # Rank each FFN once, matching the existing pilot exactly.
            for part, layers in groups.items():
                for index, layer in enumerate(layers):
                    gate, up, down = layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj
                    width = gate.out_features
                    kept_count = max(1, round(width * 0.85))
                    score = (torch.linalg.vector_norm(gate.weight.float(), dim=1)
                             * torch.linalg.vector_norm(up.weight.float(), dim=1)
                             * torch.linalg.vector_norm(down.weight.float(), dim=0))
                    if not bool(torch.isfinite(score).all()):
                        raise RuntimeError("Nonfinite channel score")
                    kept = torch.topk(score, k=kept_count, sorted=False).indices
                    remove_mask = torch.ones(width, dtype=torch.bool, device=score.device)
                    remove_mask[kept] = False
                    removed = torch.where(remove_mask)[0]
                    targets.append((part, index, down, removed, width, kept_count))
                    mask_manifest.append({"part": part, "layer": index, "original_width": width,
                                          "kept_width": kept_count, "removed_indices": removed.cpu().tolist()})
            write_json(out / "masks.json", {"score": "l2_gate_times_l2_up_times_l2_down",
                                           "layers": mask_manifest})
            report["layer_counts"] = {k: len(v) for k, v in groups.items()}
            report["planned_layer_trials"] = len(targets) * report["planned_cases"]
            warmed = False
            for entry in observations:
                with np.load(entry["path"], allow_pickle=False) as saved:
                    raw = {k: saved[k].copy() for k in (
                        "observation/image", "observation/wrist_image", "observation/state")}
                    raw["prompt"] = saved["prompt"].item()
                for seed in args.seeds:
                    folder = case_root / f"task_{entry['task_id']:02d}_seed_{seed}"
                    folder.mkdir(exist_ok=False)
                    case = {"status": "running", "task_id": entry["task_id"], "noise_seed": seed,
                            "initial_state_id": entry["initial_state_id"], "rows": []}
                    noise = torch.randn((10, 32), generator=torch.Generator(device="cpu").manual_seed(seed)).numpy()

                    def infer():
                        request = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in raw.items()}
                        torch.cuda.synchronize()
                        t0 = perf_counter()
                        actions = np.asarray(policy.infer(request, noise=noise.copy())["actions"], dtype=np.float64)
                        torch.cuda.synchronize()
                        if actions.shape != (10, 7) or not np.isfinite(actions).all():
                            raise RuntimeError("Invalid actions")
                        return actions.copy(), perf_counter() - t0

                    print(f"CASE {report['completed_cases'] + 1}/{report['planned_cases']}: "
                          f"task={entry['task_id']} seed={seed}", flush=True)
                    if not warmed:
                        infer()
                        warmed = True
                    baseline, seconds = infer()
                    repeat, _ = infer()
                    case["baseline_seconds"] = seconds
                    case["dense_repeat_max_abs"] = float(np.abs(baseline - repeat).max())
                    if not np.allclose(baseline, repeat, atol=1e-6, rtol=1e-5):
                        raise RuntimeError("Dense actions are not repeatable")
                    np.savez_compressed(folder / "reference.npz", baseline=baseline, noise=noise)
                    all_actions = []
                    for part, index, down, removed, width, kept_count in targets:
                        calls = [0]

                        def mask_input(_module, inputs):
                            calls[0] += 1
                            return (inputs[0].index_fill(-1, removed, 0), *inputs[1:])

                        handle = down.register_forward_pre_hook(mask_input)
                        try:
                            actions, seconds = infer()
                        finally:
                            handle.remove()
                        if calls[0] != (1 if part == "language" else 10):
                            raise RuntimeError("Unexpected masking hook count")
                        delta = actions - baseline
                        d = delta[:5]
                        row = {"task_id": entry["task_id"], "noise_seed": seed,
                               "part": part, "layer": index, "removed_channels": int(removed.numel()),
                               "original_width": width, "kept_width": kept_count,
                               "actual_fraction": float(removed.numel() / width),
                               "executed5_rmse": float(np.sqrt(np.mean(d**2))),
                               "executed5_position_mae": float(np.abs(d[:, :3]).mean()),
                               "executed5_rotation_mae": float(np.abs(d[:, 3:6]).mean()),
                               "executed5_gripper_mae": float(np.abs(d[:, 6]).mean()),
                               "all10_rmse": float(np.sqrt(np.mean(delta**2))),
                               "all10_max_abs": float(np.abs(delta).max()),
                               "masked_seconds_not_speedup": seconds, "hook_calls": calls[0]}
                        case["rows"].append(row)
                        report["rows"].append(row)
                        all_actions.append(actions)
                        write_json(folder / "report.json", case)
                        print(json.dumps(row), flush=True)
                    restored, _ = infer()
                    case["after_unmask_max_abs"] = float(np.abs(restored - baseline).max())
                    if not np.allclose(restored, baseline, atol=1e-6, rtol=1e-5):
                        raise RuntimeError("Unmasked reference was not restored")
                    case["status"] = "completed"
                    write_json(folder / "report.json", case)
                    np.savez_compressed(folder / "masked_actions.npz", actions=np.stack(all_actions))
                    report["completed_cases"] += 1
                    report["elapsed_seconds"] = perf_counter() - start
                    write_json(out / "report.json", report)
                    print(f"DONE {report['completed_cases']}/{report['planned_cases']}", flush=True)
            report["status"] = "completed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if runtime is not None:
            runtime.close()
        report["elapsed_seconds"] = perf_counter() - start
        write_json(out / "report.json", report)

    metrics = ("executed5_rmse", "executed5_position_mae", "executed5_rotation_mae", "executed5_gripper_mae")
    by_layer = defaultdict(list)
    for row in report["rows"]:
        by_layer[(row["part"], row["layer"])].append(row)
    summary = []
    for (part, layer), rows in sorted(by_layer.items()):
        item = {"part": part, "layer": layer, "samples": len(rows)}
        for metric in metrics:
            values = np.asarray([r[metric] for r in rows])
            item.update({metric + "_mean": float(values.mean()),
                         metric + "_median": float(np.median(values)),
                         metric + "_p95": float(np.percentile(values, 95)),
                         metric + "_max": float(values.max())})
        summary.append(item)
    write_json(out / "layer_summary.json", {"layers": summary})
    import csv
    with (out / "layers.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    print("ANALYSIS COMPLETED:", out, flush=True)


if __name__ == "__main__":
    main()
