"""Forward-only, one-layer-at-a-time FFN sensitivity pilot. No training.

Place in experiments/ffn_layer_sensitivity in the existing openpi checkout.
Preflight uses only Python's standard library and never loads a model.
Measured latency is MASKED latency, not physical-pruning speedup.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

UUID = "GPU-4c59f2ca-aca6-62ba-c50a-b4e9c716ba96"
LAB = Path("/home/intern01/vla_lab")
CAMPAIGN = LAB / "outputs/visionzip/campaign_init0_3_seed123/episodes.csv"
DEFAULT_OBS = LAB / "outputs/visionzip/libero10_task0_init0_20261130T133739_824163Z/observation.npz"
CHECKPOINT = Path("/data/intern01/checkpoints/pi05_libero_bf16/model.safetensors")
os.environ["CUDA_VISIBLE_DEVICES"] = UUID
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "4"


def command(argv):
    return subprocess.check_output(argv, text=True, stderr=subprocess.STDOUT).strip()


def preflight(args):
    issues = []
    report = {"python": sys.version, "gpu_uuid": UUID}
    if sys.version_info < (3, 11):
        issues.append("Python 3.11 or newer required")
    try:
        available = next(int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()
                         if s.startswith("MemAvailable:")) / 1024**2
        report["available_ram_gib"] = available
        if available < 32:
            issues.append("Available RAM below 32 GiB")
    except Exception as exc:
        issues.append(f"RAM check failed: {exc}")
    report["disk_free_gib"] = {}
    for p in (LAB, Path("/data")):
        try:
            free = shutil.disk_usage(p).free / 1024**3
            report["disk_free_gib"][str(p)] = free
            if free < 2:
                issues.append(f"Less than 2 GiB free: {p}")
        except Exception as exc:
            issues.append(f"Disk check failed: {p}: {exc}")
    for p in (args.observation, CHECKPOINT,
              CHECKPOINT.parent / "assets/physical-intelligence/libero/norm_stats.json",
              Path("/home/intern01/.cache/openpi/big_vision/paligemma_tokenizer.model"),
              LAB / "experiments/visionzip/serve_visionzip.py",
              LAB / "experiments/visionzip/split_t400_timed.py",
              LAB / "experiments/visionzip/visionzip_runtime.py"):
        if not p.is_file():
            issues.append(f"Missing file: {p}")
    for module in ("torch", "numpy", "safetensors", "transformers", "openpi"):
        if importlib.util.find_spec(module) is None:
            issues.append(f"Missing module: {module}")
    try:
        with CAMPAIGN.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        report["visionzip_status_counts"] = dict(Counter(r["status"] for r in rows))
        keys = {(r["task_id"], r["initial_state_id"], r["mode"]) for r in rows}
        if len(rows) != 80 or len(keys) != 80 or any(
            r["status"] != "completed" or r["pair_complete"].lower() != "true" for r in rows
        ):
            issues.append("VisionZip campaign is not fully completed; do not run this pilot yet")
    except Exception as exc:
        issues.append(f"Campaign check failed: {exc}")
    try:
        info = command(["nvidia-smi", "-i", UUID,
                        "--query-gpu=name,uuid,memory.free", "--format=csv,noheader,nounits"])
        report["gpu"] = info
        name, actual_uuid, free_mib = [x.strip() for x in info.split(",")]
        if "T400" not in name or actual_uuid != UUID or int(free_mib) < 2560:
            issues.append("T400 identity/free-VRAM check failed")
        processes = command(["nvidia-smi", "-i", UUID,
                             "--query-compute-apps=pid,process_name,used_memory",
                             "--format=csv,noheader"])
        report["compute_processes"] = processes
        if processes:
            issues.append("A compute process occupies T400; leave existing processes untouched")
    except Exception as exc:
        issues.append(f"GPU check failed: {exc}")
    report["issues"] = issues
    report["ready"] = not issues
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--run", action="store_true", help="Explicitly request model execution")
    parser.add_argument("--target", choices=("language", "expert", "both"), default="both")
    parser.add_argument("--layer", type=int, help="Optional single layer index for a quick check")
    parser.add_argument("--fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--observation", type=Path, default=DEFAULT_OBS)
    args = parser.parse_args()
    if not 0 < args.fraction < 1:
        parser.error("fraction must be between 0 and 1")
    if args.layer is not None and args.layer < 0:
        parser.error("layer must be nonnegative")
    if args.run and args.preflight_only:
        parser.error("Choose either --run or --preflight-only")
    checks = preflight(args)
    print(json.dumps(checks, ensure_ascii=False, indent=2), flush=True)
    if args.preflight_only or not args.run:
        return 0
    if not checks["ready"]:
        print("STOP: preflight blockers remain; no model was loaded.", flush=True)
        return 2

    # Import the exact existing runtime only after resource checks pass.
    sys.path.insert(0, str(LAB / "experiments/visionzip"))
    import serve_visionzip as existing
    import numpy as np
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if torch.cuda.device_count() != 1 or "T400" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Only the permitted T400 must be visible")

    def read_observation():
        with np.load(args.observation, allow_pickle=False) as saved:
            raw = {k: saved[k].copy() for k in (
                "observation/image", "observation/wrist_image", "observation/state")}
            raw["prompt"] = saved["prompt"].item()
        return raw

    raw = read_observation()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = LAB / "outputs/ffn_layer_sensitivity" / f"pilot_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running", "target": args.target, "fraction": args.fraction,
        "seed": args.seed, "observation": str(args.observation),
        "observation_sha256": hashlib.sha256(args.observation.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "preflight": checks, "rows": [], "denoise_steps": 10,
        "discrete_state_input": True, "visionzip_mode": "dense",
        "comparison_space": "Policy output after quantile unnormalization; 10x7 LIBERO actions",
        "limitations": ["One observation and one noise seed; screening only, not success rate",
                        "Masked runtime is not physical-pruning speedup",
                        "Per-layer errors do not predict combined pruning error"],
    }
    try:
        report["git_head"] = command(["git", "-C", str(LAB), "rev-parse", "HEAD"])
    except Exception:
        report["git_head"] = None
    print("Output:", out, flush=True)

    def save_report():
        (out / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    runtime = None
    try:
        with torch.inference_mode():
            config = existing.Pi0Config(
                pi05=True, discrete_state_input=True, action_horizon=10,
                action_dim=32, paligemma_variant="gemma_2b",
                action_expert_variant="gemma_300m", dtype="bfloat16",
                pytorch_compile_mode=None)
            stats = existing.normalize.load(existing.STATS_DIR)
            tokenizer = existing.LocalTokenizer(existing.TOKENIZER_PATH, config.max_token_len)
            model = existing.PI0Pytorch(config)
            existing.safetensors.torch.load_model(model, str(CHECKPOINT), strict=True, device="cpu")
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
            noise = torch.randn((10, 32), generator=torch.Generator(device="cpu").manual_seed(args.seed)).numpy()

            def infer():
                request = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in raw.items()}
                torch.cuda.synchronize()
                start = perf_counter()
                actions = np.asarray(policy.infer(request, noise=noise.copy())["actions"], dtype=np.float64)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                if actions.shape != (10, 7) or not np.isfinite(actions).all():
                    raise RuntimeError(f"Invalid action output: {actions.shape}")
                return actions.copy(), elapsed

            print("Warmup and dense reference...", flush=True)
            infer()
            baseline, baseline_seconds = infer()
            repeat, _ = infer()
            repeat_error = float(np.max(np.abs(baseline - repeat)))
            report["baseline_seconds"] = baseline_seconds
            report["dense_repeat_max_abs"] = repeat_error
            if not np.allclose(baseline, repeat, atol=1e-6, rtol=1e-5):
                raise RuntimeError("Dense repeated actions disagree; investigate determinism first")
            np.savez_compressed(out / "reference.npz", baseline=baseline, noise=noise)
            root = model.paligemma_with_expert
            groups = {"language": root.paligemma.language_model.layers,
                      "expert": root.gemma_expert.model.layers}
            parts = list(groups) if args.target == "both" else [args.target]
            for part in parts:
                layers = groups[part]
                indices = range(len(layers)) if args.layer is None else [args.layer]
                for index in indices:
                    mlp = layers[index].mlp
                    gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
                    width = gate.out_features
                    kept_count = max(1, round(width * (1 - args.fraction)))
                    score = (torch.linalg.vector_norm(gate.weight.float(), dim=1)
                             * torch.linalg.vector_norm(up.weight.float(), dim=1)
                             * torch.linalg.vector_norm(down.weight.float(), dim=0))
                    if not bool(torch.isfinite(score).all()):
                        raise RuntimeError("Nonfinite importance score")
                    # Match the old implementation's top-k selection, including ties.
                    kept = torch.topk(score, k=kept_count, sorted=False).indices
                    remove_mask = torch.ones(width, dtype=torch.bool, device=score.device)
                    remove_mask[kept] = False
                    removed = torch.where(remove_mask)[0]
                    calls = [0]

                    def mask_input(_module, inputs):
                        calls[0] += 1
                        return (inputs[0].index_fill(-1, removed, 0), *inputs[1:])

                    handle = down.register_forward_pre_hook(mask_input)
                    try:
                        actions, seconds = infer()
                    finally:
                        handle.remove()
                    expected = 1 if part == "language" else 10
                    if calls[0] != expected:
                        raise RuntimeError(f"Unexpected hook count {calls[0]} != {expected}")
                    delta = actions - baseline
                    executed = delta[:5]
                    row = {
                        "part": part, "layer": index, "original_width": width,
                        "kept_width": kept_count, "removed_channels": int(removed.numel()),
                        "actual_fraction": float(removed.numel() / width),
                        "executed5_rmse": float(np.sqrt(np.mean(executed**2))),
                        "executed5_position_mae": float(np.abs(executed[:, :3]).mean()),
                        "executed5_rotation_mae": float(np.abs(executed[:, 3:6]).mean()),
                        "executed5_gripper_mae": float(np.abs(executed[:, 6]).mean()),
                        "all10_rmse": float(np.sqrt(np.mean(delta**2))),
                        "all10_max_abs": float(np.abs(delta).max()),
                        "masked_infer_seconds_not_speedup": seconds,
                        "hook_calls": calls[0],
                    }
                    report["rows"].append(row)
                    np.savez_compressed(out / f"{part}_{index:02d}.npz", actions=actions,
                                        removed_indices=removed.cpu().numpy())
                    save_report()
                    print(json.dumps(row), flush=True)
            restored, _ = infer()
            report["after_unmask_max_abs"] = float(np.abs(restored - baseline).max())
            if not np.allclose(restored, baseline, atol=1e-6, rtol=1e-5):
                raise RuntimeError("Unmasked actions do not match dense reference")
            report["status"] = "completed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if runtime is not None:
            runtime.close()
        save_report()
    rows = report["rows"]
    if rows:
        with (out / "layers.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Completed:", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
