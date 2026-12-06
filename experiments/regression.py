"""Bit-for-bit regression of the optimization path.

    python experiments/regression.py record  ref.json [--quick]   # run the cases, store fingerprints
    python experiments/regression.py compare ref.json [--quick]   # run again, compare with ref.json

The fingerprint of a run is everything in it that does not depend on the clock: the final
iterate, the iteration and solver counters, the objective, the inexact and the exact final
gradient norms, and the SHA-256 of every recorded iteration row without its wall-time column.
Two builds that follow the same floating-point path give identical fingerprints, so a refactor
that keeps the methods is checked exactly, not within a tolerance.

The cases are the 24 runs of the validation (thesis and recommended presets, ODE and Laplace,
GD, IGD and IBFGS, M = 32 and 64); --quick keeps the 12 with M = 32. The executable comes from
SIMOPT_EXE (default build/release/simopt)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLOCK_KEYS = {"seconds", "cpu_seconds", "state_seconds", "adjoint_seconds", "probe_seconds"}


def cases(quick: bool):
    for preset in ("thesis", "recommended"):
        for prob in ("ode", "laplace"):
            for M in ((32,) if quick else (32, 64)):
                for meth in ("gd", "igd", "ibfgs"):
                    yield f"{preset}/{prob}_{meth}_M{M}", {
                        "preset": preset, "method": meth, "problem": {"type": prob, "M": M},
                        "stop": {"max_time": 1e9}}


def fingerprint(run_dir: Path) -> dict:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    summary = {k: v for k, v in run["summary"].items() if k not in CLOCK_KEYS}
    h = hashlib.sha256()
    with open(run_dir / "iterations.csv", newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        header = next(rows)
        keep = [i for i, name in enumerate(header) if name != "elapsed"]
        for row in [header, *rows]:
            h.update(",".join(row[i] for i in keep).encode() + b"\n")
    return {"summary": summary, "reference": run.get("reference"), "iterations_sha256": h.hexdigest()}


def run_case(exe: str, cfg: dict, work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    (work / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    out = work / "run"
    subprocess.run([exe, "run", (work / "cfg.json").as_posix(), "--out", out.as_posix(), "--quiet"], check=True)
    return fingerprint(out)


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in ("record", "compare"):
        print(__doc__)
        return 2
    mode, ref = sys.argv[1], Path(sys.argv[2])
    quick = "--quick" in sys.argv
    exe = os.environ.get("SIMOPT_EXE", str(ROOT / "build" / "release" / "simopt"))
    stored = json.loads(ref.read_text(encoding="utf-8")) if mode == "compare" else {}
    result, failures = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for name, cfg in cases(quick):
            fp = run_case(exe, cfg, Path(tmp) / name.replace("/", "_"))
            result[name] = fp
            if mode == "compare":
                same = stored.get(name) == fp
                failures += [] if same else [name]
                print(f"{'ok  ' if same else 'DIFF'} {name}", flush=True)
            else:
                print(f"     {name}: {fp['summary']['iterations']} iterations", flush=True)
    if mode == "record":
        ref.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        print(f"{len(result)} fingerprints written to {ref}")
        return 0
    print(f"{len(result) - len(failures)}/{len(result)} identical")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
