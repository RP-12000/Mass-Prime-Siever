#!/usr/bin/env python3
"""Run Mass Prime Siever inside one Kaggle session and leave a resumable state in the output.

One siever process per GPU, each with its own slice of [P0, P1). Before the session limit the
processes get SIGINT, which makes them checkpoint into core_*.p. Everything is kept under
/kaggle/working/siever_state, which Kaggle saves as the notebook's output. For the next session,
add the previous version's output as an input ("Add Input" -> your notebook) and run again:
the state is copied back and every slice resumes where it stopped.

Example (first session):
    python kaggle_run.py --b 2 --c -25 --n0 3600000 --n1 5000000 --mod 2 --res 1 \
        --p0 1000000000000 --p1 2000000000000 --hours 11.5
"""
import argparse
import glob
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINARY = os.path.join(ROOT, "build", "mass-prime-siever")
STATE_FILES = ("worktodo.txt", "prime.ini", "siever.log", "elapsed.checkpoint",
               "relations.p", "results.json")


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
        return sum(1 for line in out.splitlines() if line.startswith("GPU"))
    except (OSError, subprocess.CalledProcessError):
        return 0


def last_progress_line(log_path, tail_bytes=65536):
    """Last "global x/y chunks" line of siever.log, read from the end of the file (the log can be large)."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - tail_bytes))
            lines = f.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if "chunks (" in line:
            return line.strip()
    return lines[-1].strip() if lines else None


def find_nvrtc():
    """Path of an NVRTC library for the CUDA backend (Kaggle ships it with the CUDA toolkit and pip)."""
    patterns = ["/usr/local/cuda*/lib64/libnvrtc.so*", "/usr/lib/x86_64-linux-gnu/libnvrtc.so*"]
    patterns += [os.path.join(p, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*") for p in sys.path if p]
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            if "builtins" not in path and "alt" not in os.path.basename(path):
                return path
    return None


def self_test(env, backend, gpu_sieve=1, scratch="/tmp/siever_selftest"):
    """Sieve a small range on the GPU backend alone and on the CPU alone; the relations must match."""
    item = "Factor=2,-25,10000000000,10020000000,3600000,5000000,2,1\n"
    out = {}
    for name, ini in (("gpu", f"CPU_count=0\nMemoryAllowed=16\nUseGPU=1\nGPU_device=0\nGPU_backend={backend}\n"
                              f"GPU_threads=2\nGPU_sieve={gpu_sieve}\nGPU_strict={gpu_sieve}\n"),
                      ("cpu", f"CPU_count={os.cpu_count() or 2}\nMemoryAllowed=16\nUseGPU=0\n")):
        d = os.path.join(scratch, name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        with open(os.path.join(d, "worktodo.txt"), "w") as f:
            f.write(item)
        with open(os.path.join(d, "prime.ini"), "w") as f:
            f.write(ini)
        rc = subprocess.run([BINARY], cwd=d, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env=env).returncode
        if rc != 0:
            print(f"Self-test ({name}): siever exited with code {rc}; see", os.path.join(d, "siever.log"))
            return False
        with open(os.path.join(d, "siever.log")) as f:
            log = f.read()
        if name == "gpu" and "GPU enabled" not in log:
            print("Self-test: no GPU backend came up; see", os.path.join(d, "siever.log"))
            return False
        if name == "gpu" and gpu_sieve and ("GPU sieve disabled" in log or "sieve kernels unavailable" in log):
            print("Self-test: the GPU sieve fell back to the CPU (slower); see", os.path.join(d, "siever.log"))
        rel = os.path.join(d, "relations.p")
        out[name] = sorted(open(rel).read().split("\n")) if os.path.exists(rel) else []
    ok = out["gpu"] == out["cpu"] and len(out["cpu"]) > 1
    print(f"Self-test ({backend}): GPU {len(out['gpu']) - 1} relations, CPU {len(out['cpu']) - 1} relations ->",
          "OK" if ok else "MISMATCH")
    return ok


def update_ini(path, values):
    """Set the given keys in a prime.ini, keeping every other line."""
    lines = [l for l in open(path).read().splitlines() if l.split("=", 1)[0].strip() not in values]
    lines += [f"{k}={v}" for k, v in values.items()]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def restore(state_dir, input_root):
    """Copy the newest previous state from /kaggle/input into state_dir (only if state_dir is empty)."""
    if os.path.isdir(state_dir) and os.listdir(state_dir):
        return False
    candidates = glob.glob(os.path.join(input_root, "**", "siever_state"), recursive=True)
    if not candidates:
        return False
    newest = max(candidates, key=lambda d: max((os.path.getmtime(f) for f in
                                                glob.glob(os.path.join(d, "**", "*"), recursive=True)),
                                               default=0))
    shutil.copytree(newest, state_dir, dirs_exist_ok=True)
    print(f"Restored state from {newest}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=2)
    ap.add_argument("--c", type=int, default=-25)
    ap.add_argument("--n0", type=int, default=3600000)
    ap.add_argument("--n1", type=int, default=5000000)
    ap.add_argument("--mod", type=int, default=2)
    ap.add_argument("--res", type=int, default=1)
    ap.add_argument("--p0", type=int, help="first sieve prime (new run only)")
    ap.add_argument("--p1", type=int, help="end of sieve prime range (new run only)")
    ap.add_argument("--hours", type=float, default=11.5, help="stop and checkpoint after this long")
    ap.add_argument("--gpus", type=int, default=None, help="number of GPU workers (default: all)")
    ap.add_argument("--cpu-threads", type=int, default=None,
                    help="CPU threads per worker (default: spread the free cores over the workers)")
    ap.add_argument("--user", default="",
                    help="your name for the results (results.json \"user\"; empty = ANONYMOUS)")
    ap.add_argument("--gpu-sieve", type=int, default=1, choices=[0, 1],
                    help="1 = generate the primes on the GPU too and stop rather than fall back to CPU "
                         "sieving (GPU_strict); the CPU stays nearly idle")
    ap.add_argument("--gpu-threads", type=int, default=2,
                    help="feeder threads per GPU worker; one sieves on the CPU while another's chunk is on the GPU")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "opencl"])
    ap.add_argument("--skip-self-test", action="store_true")
    ap.add_argument("--report-minutes", type=float, default=30,
                    help="print each worker's progress this often (0 = never)")
    ap.add_argument("--state", default="/kaggle/working/siever_state")
    ap.add_argument("--input", default="/kaggle/input")
    args = ap.parse_args()
    user = " ".join(args.user.split()) or "ANONYMOUS"   # one line, no stray spaces

    if not os.path.exists(BINARY):
        subprocess.run(["bash", os.path.join(ROOT, "kaggle", "setup.sh")], check=True)

    restored = restore(args.state, args.input)
    os.makedirs(args.state, exist_ok=True)
    slots = sorted(d for d in os.listdir(args.state) if d.startswith("gpu"))

    if not slots:
        if args.p0 is None or args.p1 is None:
            sys.exit("No previous state found: give --p0 and --p1 for a new run.")
        n = args.gpus if args.gpus is not None else max(1, gpu_count())
        step = (args.p1 - args.p0) // n
        cpu = args.cpu_threads
        if cpu is None:
            cpu = max(0, (os.cpu_count() or 2) - n * args.gpu_threads) // n  # a core per feeder thread
        for i in range(n):
            lo = args.p0 + i * step
            hi = args.p1 if i == n - 1 else lo + step
            d = os.path.join(args.state, f"gpu{i}")
            os.makedirs(d)
            line = f"Factor={args.b},{args.c},{lo},{hi},{args.n0},{args.n1}"
            if args.mod > 1:
                line += f",{args.mod},{args.res}"
            with open(os.path.join(d, "worktodo.txt"), "w") as f:
                f.write(line + "\n")
            with open(os.path.join(d, "prime.ini"), "w") as f:
                f.write(f"CPU_count={cpu}\nMemoryAllowed=64\nUseGPU=1\nGPU_device={i}\nGPU_backend={args.backend}\n"
                        f"GPU_threads={args.gpu_threads}\nGPU_sieve={args.gpu_sieve}\nGPU_strict={args.gpu_sieve}\n"
                        f"User={user}\n")
            print(f"gpu{i}: {line}  (CPU_count={cpu}, User={user})")
        slots = sorted(d for d in os.listdir(args.state) if d.startswith("gpu"))
    else:
        if not restored:
            print("Continuing state already in", args.state)
        # 14.0: a state saved by an older version keeps its ranges and checkpoints, but runs with the
        # current thread / GPU sieve settings.
        n = len(slots)
        cpu = args.cpu_threads
        if cpu is None:
            cpu = max(0, (os.cpu_count() or 2) - n * args.gpu_threads) // n
        for slot in slots:
            ini = os.path.join(args.state, slot, "prime.ini")
            if os.path.exists(ini) and not os.path.exists(os.path.join(args.state, slot, "results.json")):
                update_ini(ini, {"CPU_count": cpu, "GPU_threads": args.gpu_threads, "GPU_sieve": args.gpu_sieve,
                                 "GPU_strict": args.gpu_sieve, "User": user})
                print(f"{slot}: CPU_count={cpu}, GPU_threads={args.gpu_threads}, GPU_sieve={args.gpu_sieve}")

    env = dict(os.environ)
    if "SIEVER_NVRTC" not in env:
        nvrtc = find_nvrtc()
        if nvrtc:
            env["SIEVER_NVRTC"] = nvrtc
            print("NVRTC:", nvrtc)
        else:
            print("NVRTC not found: the CUDA backend is off, OpenCL will be used")

    if not args.skip_self_test and not self_test(env, args.backend, args.gpu_sieve):
        if args.backend != "opencl" and self_test(env, "opencl", args.gpu_sieve):
            print("Falling back to OpenCL for this session")
            for slot in slots:
                ini = os.path.join(args.state, slot, "prime.ini")
                text = open(ini).read()
                text = "\n".join(l for l in text.splitlines() if not l.startswith("GPU_backend")) + "\nGPU_backend=opencl\n"
                open(ini, "w").write(text)
        else:
            sys.exit("GPU self-test failed; not starting the run.")

    procs = []
    for slot in slots:
        d = os.path.join(args.state, slot)
        if os.path.exists(os.path.join(d, "results.json")):
            print(f"{slot}: already finished, results.json present")
            continue
        log = open(os.path.join(d, "stdout.txt"), "a")
        procs.append((slot, subprocess.Popen([BINARY], cwd=d, stdin=subprocess.DEVNULL,
                                              stdout=log, stderr=subprocess.STDOUT, env=env)))
        print(f"{slot}: started", flush=True)

    start = time.time()
    deadline = start + args.hours * 3600
    next_report = start + args.report_minutes * 60 if args.report_minutes > 0 else float("inf")
    while procs and time.time() < deadline:
        if all(p.poll() is not None for _, p in procs):
            break
        time.sleep(30)
        if time.time() >= next_report:
            elapsed = (time.time() - start) / 3600
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC, {elapsed:.2f} h]", flush=True)
            for slot, p in procs:
                state = "running" if p.poll() is None else f"exited ({p.returncode})"
                line = last_progress_line(os.path.join(args.state, slot, "siever.log"))
                print(f"  {slot} {state}: {line or 'no progress line yet'}", flush=True)
            next_report += args.report_minutes * 60
    for slot, p in procs:
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
    for slot, p in procs:
        try:
            p.wait(timeout=900)
        except subprocess.TimeoutExpired:
            p.kill()
        print(f"{slot}: exit code {p.returncode}")

    for slot in slots:
        d = os.path.join(args.state, slot)
        backend = subprocess.run(["grep", "-m1", "GPU enabled", os.path.join(d, "siever.log")],
                                 capture_output=True, text=True).stdout.strip()
        if backend:
            print(backend)
        tail = subprocess.run(["tail", "-n", "3", os.path.join(d, "siever.log")],
                              capture_output=True, text=True).stdout
        print(f"--- {slot} ---\n{tail}")

    results = [os.path.join(args.state, slot, "results.json") for slot in slots]
    if all(os.path.exists(r) for r in results):
        merged = os.path.join(os.path.dirname(args.state.rstrip("/")) or ".", "candidates.txt")
        subprocess.run([sys.executable, os.path.join(ROOT, "kaggle", "merge_results.py"), *results,
                        "-o", merged], check=False)
    else:
        print("Not finished yet: run the notebook again with this version's output as input.")


if __name__ == "__main__":
    main()
