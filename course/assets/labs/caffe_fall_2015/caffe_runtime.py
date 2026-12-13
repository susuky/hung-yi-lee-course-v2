"""Run the 2015 Caffe CPU build from Windows/WSL or Linux."""
from pathlib import Path
import os
import subprocess
import sys

LAB = Path(__file__).resolve().parent
PROJECT = LAB.parents[2]
DEFAULT_RUNTIME = LAB / "runtime"

def runtime_path():
    return Path(os.environ.get("CAFFE_2015_RUNTIME", str(DEFAULT_RUNTIME))).resolve()

def _wsl_path(path):
    return subprocess.check_output(
        ["wsl", "-d", "Ubuntu", "--", "wslpath", "-u", str(Path(path).resolve().as_posix())],
        text=True, encoding="utf-8").strip()

def command(script, args=(), threads=1):
    runtime = runtime_path()
    script = Path(script)
    if not script.is_absolute() and (LAB / script).exists(): script = LAB / script
    args = list(map(str, args))
    if os.name == "nt":
        for i in range(1, len(args)):
            if args[i-1] in ("--data", "--out", "--config"):
                args[i] = _wsl_path(args[i]) if Path(args[i]).is_absolute() else Path(args[i]).as_posix()
        r, cwd, script = map(_wsl_path, (runtime, LAB, script))
        env = [
            "LD_LIBRARY_PATH=" + r + "/deps/usr/lib/x86_64-linux-gnu:" + r + "/build/lib",
            "PYTHONPATH=" + r + "/source/python:" + r + "/python-deps",
            "OPENBLAS_NUM_THREADS=" + str(threads), "OMP_NUM_THREADS=" + str(threads),
            "GLOG_minloglevel=2"]
        return ["wsl", "-d", "Ubuntu", "--cd", cwd, "--", "env"] + env + [
            "/usr/bin/python3.10", script] + list(map(str, args))
    env = [
        "LD_LIBRARY_PATH=" + str(runtime / "deps/usr/lib/x86_64-linux-gnu") + ":" + str(runtime / "build/lib"),
        "PYTHONPATH=" + str(runtime / "source/python") + ":" + str(runtime / "python-deps"),
        "OPENBLAS_NUM_THREADS=" + str(threads), "OMP_NUM_THREADS=" + str(threads),
        "GLOG_minloglevel=2"]
    return ["env"] + env + ["/usr/bin/python3.10", str(Path(script).resolve())] + list(map(str, args))

def run(script, args=(), threads=1, **kwargs):
    return subprocess.run(command(script, args, threads), cwd=LAB, check=True, **kwargs)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python caffe_runtime.py SCRIPT.py [arguments]")
    run(sys.argv[1], sys.argv[2:])
