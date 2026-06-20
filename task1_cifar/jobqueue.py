"""Tiny multi-GPU job queue.

Each job is a subprocess (a `python train.py ...` invocation). One worker thread
per GPU pulls jobs from a shared queue and runs them with CUDA_VISIBLE_DEVICES
pinned to that GPU. Because every job is itself idempotent (resume + done.json),
re-running the driver after switching from 2 to 4 GPUs simply spreads the
remaining work over more cards -- finished jobs are skipped instantly.

Usage from a driver script:
    from jobqueue import run_queue
    run_queue(jobs, gpus=[0, 1])          # jobs = list of (name, argv_list)
"""
import os
import queue
import subprocess
import threading
import time


def _worker(gpu_id, job_q, results, lock, env_base, cwd):
    while True:
        try:
            name, argv = job_q.get_nowait()
        except queue.Empty:
            return
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        log_path = os.path.join(cwd, "runs", name + ".log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with lock:
            print(f"[gpu {gpu_id}] START {name}", flush=True)
        t0 = time.time()
        with open(log_path, "a") as logf:
            logf.write(f"\n===== launch {name} on gpu {gpu_id} =====\n")
            logf.flush()
            ret = subprocess.call(argv, env=env, cwd=cwd, stdout=logf,
                                  stderr=subprocess.STDOUT)
        dt = time.time() - t0
        with lock:
            status = "OK" if ret == 0 else f"FAIL(ret={ret})"
            print(f"[gpu {gpu_id}] {status} {name} ({dt:.0f}s) -> {log_path}", flush=True)
        results.append((name, ret))
        job_q.task_done()


def run_queue(jobs, gpus, cwd=None, env_base=None):
    """jobs: list of (name, argv_list). gpus: list of int device ids."""
    cwd = cwd or os.path.dirname(os.path.abspath(__file__))
    env_base = env_base or os.environ.copy()
    job_q = queue.Queue()
    for j in jobs:
        job_q.put(j)
    results, lock = [], threading.Lock()

    threads = []
    for g in gpus:
        t = threading.Thread(target=_worker,
                             args=(g, job_q, results, lock, env_base, cwd))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    print("\n===== job queue summary =====", flush=True)
    for name, ret in results:
        print(f"  {'OK ' if ret == 0 else 'ERR'} {name}", flush=True)
    n_fail = sum(1 for _, r in results if r != 0)
    print(f"{len(results)} jobs, {n_fail} failed", flush=True)
    return results
