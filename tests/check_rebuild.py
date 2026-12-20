"""Compare clean worker builds in isolated directories using the current toolchain."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def build_once(directory):
    shutil.copyfile(ROOT / "Makefile", directory / "Makefile")
    for name in ("src", "tests", "profiles", "vision"):
        shutil.copytree(ROOT / name, directory / name, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["make", "-s", "-j1", "all"], cwd=directory, check=True)
    return {
        name: hashlib.sha256((directory / "build/bin" / name).read_bytes()).hexdigest()
        for name in ("spark_device.o", "prefill.o", "upload.o", "vision.o", "worker")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    scratch = ROOT / "build"
    scratch.mkdir(exist_ok=True)
    baseline = None
    for i in range(args.runs):
        with tempfile.TemporaryDirectory(prefix="rebuild-", dir=scratch) as tmp:
            result = build_once(Path(tmp))
        print(f"Build {i+1}/{args.runs}   {result['worker']}", flush=True)
        if baseline is None:
            baseline = result
        else:
            changed = [name for name in baseline if baseline[name] != result[name]]
            if changed:
                raise SystemExit("Build differs from first run in " + ", ".join(changed))
    print("PASS identical device objects and worker")


if __name__ == "__main__":
    main()
