"""Locate existing OpenPI sources, preflight, then launch the FFN pilot.

No installation, download, process termination or original-repository edits.
--wait optionally queues the pilot until the existing campaign AND GPU are free.
"""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Check readiness every 120 seconds")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--max-wait-hours", type=float, default=24)
    args = parser.parse_args()
    if args.max_wait_hours <= 0:
        parser.error("max-wait-hours must be positive")
    lab = Path("/home/intern01/vla_lab")
    pilot = Path(__file__).resolve().with_name("pilot_layer_sensitivity.py")
    if not pilot.is_file():
        raise SystemExit(f"Missing pilot file: {pilot}")
    tree = ast.parse(pilot.read_text(encoding="utf-8"))
    if not any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body):
        raise SystemExit("Pilot file is incomplete: missing main()")

    candidates = [lab / "src", lab / "openpi/src", lab / "openpi0.5/src",
                  Path("/data/intern01/openpi0.5-pruning/src"),
                  Path("/home/intern01/openpi0.5/src"), Path("/home/intern01/openpi/src")]
    # Only inspect direct children of the named lab; no broad filesystem scan.
    candidates.extend(p / "src" for p in lab.iterdir() if p.is_dir() and not p.name.startswith("."))
    source = next((p for p in candidates if (p / "openpi/models_pytorch/pi0_pytorch.py").is_file()), None)
    if source is None:
        raise SystemExit("Could not locate existing OpenPI source. Checked: " + ", ".join(map(str, candidates)))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source) + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONUNBUFFERED"] = "1"
    print("Using existing OpenPI source (read only):", source, flush=True)
    deadline = time.monotonic() + args.max_wait_hours * 3600
    while True:
        checked = subprocess.run([sys.executable, "-u", str(pilot), "--preflight-only"],
                                 cwd=lab, env=env, text=True, capture_output=True)
        if checked.returncode:
            print(checked.stdout, flush=True)
            print(checked.stderr, flush=True)
            return checked.returncode
        try:
            report = json.loads(checked.stdout)
        except json.JSONDecodeError:
            print(checked.stdout, flush=True)
            print(checked.stderr, flush=True)
            raise SystemExit("Could not parse preflight output; no model was loaded")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if args.check_only:
            return 0
        if report["ready"]:
            break
        allowed_wait_reasons = (
            "VisionZip campaign is not fully completed",
            "T400 identity/free-VRAM check failed",
            "A compute process occupies T400",
        )
        identity_ok = "NVIDIA T400" in report.get("gpu", "") and report["gpu_uuid"] in report.get("gpu", "")
        waitable = identity_ok and all(any(reason.startswith(prefix) for prefix in allowed_wait_reasons)
                                      for reason in report["issues"])
        if not args.wait or not waitable:
            print("STOP: no model loaded. Resolve the reported blockers first.", flush=True)
            return 2
        if time.monotonic() >= deadline:
            print("STOP: waiting deadline reached. Existing processes were left untouched.", flush=True)
            return 2
        print("WAIT: campaign/GPU busy; checking again in 120 seconds. No process will be stopped.", flush=True)
        time.sleep(120)
    print("Ready. Starting one-observation, seed-123, both-module sensitivity pilot.", flush=True)
    return subprocess.run([sys.executable, "-u", str(pilot), "--run", "--target", "both"],
                          cwd=lab, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
