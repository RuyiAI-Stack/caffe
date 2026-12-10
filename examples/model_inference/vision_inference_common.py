#!/usr/bin/env python3
"""Deterministic CPU inference fixtures and measurements for task-book CNNs."""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import select
import subprocess
import time

import numpy as np

SEED = 20261009
INPUT_SHAPE = (1, 3, 224, 224)
MODELS = ("vgg16", "resnet50", "mobilenetv1")
# Enough measured forwards to dominate the attach handshake on a CPU. Fixed
# counts across variants; task-book single-thread multi-session runs are separate.
ITERATIONS = {"vgg16": 20, "resnet50": 50, "mobilenetv1": 200}
CHUNK = 1 << 20


def _rng(name, seed=SEED):
    salt = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")
    return np.random.RandomState(seed ^ salt)


def fill_tensor(array, key, role, seed=SEED, weight_gain=1.0):
    """Fill a contiguous float32 tensor; integer-derived random floats are stable."""
    if array.dtype != np.float32 or not array.flags.c_contiguous:
        raise ValueError(f"{key}: expected contiguous float32 tensor")
    if role in ("zero", "one"):
        array.fill(1.0 if role == "one" else 0.0)
        return
    if role not in ("weight", "bias", "input"):
        raise ValueError(f"{key}: unknown parameter role {role}")
    fan_in = max(1, math.prod(array.shape[1:])) if role == "weight" else 1
    scale = np.float32(math.sqrt(6.0 / fan_in) * weight_gain if role == "weight"
                       else 0.01 if role == "bias" else 1.0)
    rng = _rng(key, seed)
    flat = array.reshape(-1)
    for start in range(0, flat.size, CHUNK):
        target = flat[start:start + CHUNK]
        values = rng.randint(0, 1 << 24, size=target.size, dtype=np.uint32)
        target[:] = (values.astype(np.float32) * np.float32(1.0 / (1 << 23))
                     - np.float32(1.0)) * scale


def deterministic_input(seed=SEED):
    data = np.empty(INPUT_SHAPE, dtype=np.float32)
    fill_tensor(data, "data", "input", seed)
    return data


class TensorDigester:
    """Canonical hash of named, shaped little-endian float32 tensors."""
    def __init__(self):
        self._hash = hashlib.sha256()

    def update(self, name, array):
        self._hash.update(name.encode("utf-8") + b"\0")
        self._hash.update(json.dumps(list(array.shape), separators=(",", ":")).encode() + b"\0")
        view = np.ascontiguousarray(array, dtype="<f4").reshape(-1)
        for start in range(0, view.size, CHUNK):
            self._hash.update(memoryview(view[start:start + CHUNK]).cast("B"))

    def hexdigest(self):
        return self._hash.hexdigest()


def input_hash(data):
    digest = TensorDigester()
    digest.update("data", data)
    return digest.hexdigest()


def validate_probabilities(first, repeat, alternate):
    for array in (first, repeat, alternate):
        if array.shape != (1, 1000):
            raise ValueError(f"unexpected classifier output shape {array.shape}")
        if not np.isfinite(array).all() or np.min(array) < 0.0:
            raise ValueError("nonfinite or negative classifier probabilities")
        np.testing.assert_allclose(array.sum(axis=1), 1.0, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(first, repeat, rtol=1e-4, atol=1e-6)
    difference = float(np.max(np.abs(first - alternate)))
    if difference <= 1e-8:
        raise ValueError("two distinct inputs produced indistinguishable classifier outputs")
    return difference


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_openblas():
    """When set by a platform, verify the BLAS used by this very process."""
    path = os.environ.get("MODEL_OPENBLAS_LIBRARY")
    if not path:
        return None
    required = os.environ["MODEL_OPENBLAS_VERSION"]
    requested = int(os.environ["MODEL_OPENBLAS_THREADS"])
    actual_path = os.path.realpath(path)
    library = ctypes.CDLL(path)
    library.openblas_get_config.restype = ctypes.c_char_p
    library.openblas_set_num_threads.argtypes = [ctypes.c_int]
    library.openblas_set_num_threads(requested)
    config = library.openblas_get_config().decode()
    parallel = library.openblas_get_parallel()
    threads = library.openblas_get_num_threads()
    if config.split()[1] != required or threads != requested or (requested > 1 and not parallel):
        raise RuntimeError(f"OpenBLAS contract failed: {actual_path}: {config}; threads={threads}")
    mapped = []
    maps = Path("/proc/self/maps")
    if maps.is_file():
        for line in maps.read_text().splitlines():
            if "libopenblas" in line:
                field = line.split(maxsplit=5)
                if len(field) == 6 and field[5].startswith("/"):
                    mapped.append(os.path.realpath(field[5]))
        mapped = sorted(set(mapped))
        if actual_path not in mapped:
            raise RuntimeError(f"expected OpenBLAS is not mapped: {actual_path}")
        if required == "0.3.34" and any("0.3.25" in name for name in mapped):
            raise RuntimeError(f"system OpenBLAS 0.3.25 is also mapped: {mapped}")
    expected_target = os.environ.get("MODEL_OPENBLAS_TARGET")
    if expected_target and expected_target.upper() not in config.upper():
        raise RuntimeError(f"wrong OpenBLAS core: expected {expected_target}: {config}")
    return {"path": actual_path, "config": config, "threads": threads, "parallel": parallel,
            "sha256": file_hash(actual_path), "mapped_openblas": mapped}


def _cgroup_parent():
    mount = Path("/sys/fs/cgroup/perf_event")
    if not Path("/.dockerenv").is_file() or not mount.is_dir():
        raise RuntimeError("cgroup profiling requires this container's perf_event v1 mount")
    pid = str(os.getpid())
    if pid in (mount / "cgroup.procs").read_text().split():
        return mount, mount
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, relpath = line.split(":", 2)
        if "perf_event" in controllers.split(","):
            parent = mount / relpath.lstrip("/")
            if pid in (parent / "cgroup.procs").read_text().split():
                return mount, parent
    raise RuntimeError("cannot confirm ownership of perf_event cgroup")


@contextlib.contextmanager
def perf_window(args=None, scope="task", cpus=""):
    """Attach perf after model warmup; stop it before checks or JSON emission."""
    if not args:
        yield
        return
    if args[:2] not in (["perf", "stat"], ["perf", "record"]):
        raise ValueError("--perf-window expects perf stat or perf record")
    if scope not in ("task", "cgroup") or (scope == "cgroup" and args[1] != "stat"):
        raise ValueError("cgroup mode is supported for perf stat only")
    process = None
    group = parent = None
    group_created = moved = False
    try:
        target = ["-p", str(os.getpid())]
        prefix = []
        if scope == "cgroup":
            mount, parent = _cgroup_parent()
            if sorted(os.sched_getaffinity(0)) != sorted(int(cpu) for cpu in cpus.split(",")):
                raise RuntimeError("model process was not pinned to the preflight CPU set")
            group = parent / f"yb-model-{os.getpid()}"
            group.mkdir()
            group_created = True
            (group / "cgroup.procs").write_text(str(os.getpid()) + "\n")
            moved = True
            target = ["--no-aggr", "--no-big-num", "-a", "-C", cpus,
                      "-G", str(group.relative_to(mount))]
            # The perf controller must not be in the measured child cgroup.
            prefix = ["/bin/sh", "-c", 'printf "%s\\n" "$$" > "$1/cgroup.procs" || exit 125; '
                      'shift; exec "$@"', "yb-model-perf", str(parent)]
        command = [*prefix, *args, *target, "--", "/bin/sh", "-c",
                   "printf 'READY\\n'; IFS= read -r done"]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   env={**os.environ, "LC_ALL": "C"})
        if not select.select([process.stdout], [], [], 60)[0] or process.stdout.readline() != b"READY\n":
            raise RuntimeError("perf did not attach before the inference window")
        yield
    finally:
        try:
            if process is not None:
                try:
                    process.communicate(b"END\n", timeout=240)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                    raise
                if process.returncode != 0:
                    raise subprocess.CalledProcessError(process.returncode, args)
        finally:
            if group_created:
                assert parent is not None and group is not None
                if moved:
                    (parent / "cgroup.procs").write_text(str(os.getpid()) + "\n")
                group.rmdir()


def run_inference(forward, data, mode, iterations, warmup, profile_args, scope, cpus):
    """forward returns a synchronized ndarray; no initialization inside timing."""
    if iterations <= 0 or warmup <= 0:
        raise ValueError("iterations and warmup must be positive")
    first = forward(data).copy()
    repeat = forward(data).copy()
    alternate = forward(-data).copy()
    difference = validate_probabilities(first, repeat, alternate)
    summary = {"status": "passed", "output_shape": list(first.shape),
               "probabilities": first.reshape(-1).tolist(),
               "max_repeat_error": float(np.max(np.abs(first - repeat))),
               "max_alternate_input_difference": difference}
    if mode == "benchmark":
        for _ in range(warmup):
            forward(data, collect=False)
        with perf_window(profile_args, scope, cpus):
            start = time.perf_counter_ns()
            for _ in range(iterations):
                forward(data, collect=False)
            elapsed = time.perf_counter_ns() - start
        result = forward(data).copy()
        validate_probabilities(first, result, alternate)
        summary["measurement"] = {
            "scope": "forward-only CPU measured loop after warmup",
            "warmup": warmup, "iterations": iterations, "elapsed_ns": elapsed,
            "average_forward_ms": elapsed / iterations / 1e6,
            "images_per_second": iterations * 1e9 / elapsed,
            "perf_scope": scope if profile_args else None,
        }
        print(f"Average Forward pass: {elapsed / iterations / 1e6:.9f} ms.", flush=True)
        print(f"Total Time: {elapsed / 1e6:.9f} ms.", flush=True)
        print("Inference benchmark completed", flush=True)
    return summary


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=("functional", "benchmark"), default="benchmark")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--perf-scope", choices=("task", "cgroup"), default="task")
    parser.add_argument("--perf-cpus", default="")
    parser.add_argument("--perf-window", nargs=argparse.REMAINDER)


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
