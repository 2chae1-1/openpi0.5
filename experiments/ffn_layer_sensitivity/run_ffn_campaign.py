"""Sequential observation capture + FFN campaign. Run in model Python 3.11 env."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    lab = Path("/home/intern01/vla_lab")
    sim_python = Path("/data/intern01/libero-eval/.venv/bin/python")
    candidates = [lab / "src", lab / "openpi/src", lab / "openpi0.5/src",
                  Path("/data/intern01/openpi0.5-pruning/src")]
    source = next((p for p in candidates if (p / "openpi/models_pytorch/pi0_pytorch.py").is_file()), None)
    if source is None:
        raise SystemExit("Existing OpenPI source not found; nothing installed")
    client = source.parent / "packages/openpi-client/src"
    for p in (client / "openpi_client", sim_python,
              here / "capture_ffn_observations.py", here / "campaign_layer_sensitivity.py",
              here / "pilot_layer_sensitivity.py"):
        if not p.exists():
            raise SystemExit(f"Missing: {p}")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(source), str(client), env.get("PYTHONPATH", "")))
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONUNBUFFERED"] = "1"
    checked = subprocess.run([sys.executable, "-u", str(here / "pilot_layer_sensitivity.py"),
                              "--preflight-only"], cwd=lab, env=env, text=True, capture_output=True)
    print(checked.stdout, flush=True)
    if checked.returncode:
        print(checked.stderr, flush=True)
        return checked.returncode
    ready = json.loads(checked.stdout)["ready"]
    if args.check_only:
        return 0 if ready else 2
    if not ready:
        raise SystemExit("Not ready; existing processes left untouched")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = lab / "outputs/ffn_layer_sensitivity" / f"campaign_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    print("CAMPAIGN OUTPUT:", out, flush=True)
    with (out / "runner.log").open("x", encoding="utf-8", buffering=1) as log:
        def run(argv, process_env, workdir=lab):
            log.write("COMMAND: " + " ".join(map(str, argv)) + "\n")
            with subprocess.Popen(list(map(str, argv)), cwd=workdir, env=process_env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                code = proc.wait()
            if code:
                raise RuntimeError(f"Child exited with code {code}; see {out / 'runner.log'}")

        sim_env = env.copy()
        # Match the already-successful VisionZip simulator environment exactly.
        eval_root = Path("/data/intern01/libero-eval")
        libero_source = source.parent / "third_party/libero"
        osmesa_library = eval_root / "osmesa/usr/lib/x86_64-linux-gnu"
        if not (libero_source / "libero").is_dir() or not osmesa_library.is_dir():
            raise RuntimeError("Existing LIBERO/OSMesa paths not found; nothing installed")
        sim_env["PYTHONPATH"] = os.pathsep.join((str(libero_source), str(client)))
        sim_env["LIBERO_CONFIG_PATH"] = str(eval_root / "config")
        sim_env["CUDA_VISIBLE_DEVICES"] = ""
        sim_env["MUJOCO_GL"] = "osmesa"
        sim_env["PYOPENGL_PLATFORM"] = "osmesa"
        sim_env["LD_LIBRARY_PATH"] = str(osmesa_library) + (
            os.pathsep + sim_env["LD_LIBRARY_PATH"] if sim_env.get("LD_LIBRARY_PATH") else "")
        observations = out / "observations"
        run([sim_python, "-u", here / "capture_ffn_observations.py", "--output-dir", observations],
            sim_env, source.parent)
        run([sys.executable, "-u", here / "campaign_layer_sensitivity.py",
             "--manifest", observations / "manifest.json", "--output-dir", out / "analysis"], env)
    print("CAMPAIGN COMPLETED:", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
