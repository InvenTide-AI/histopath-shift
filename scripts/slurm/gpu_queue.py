"""Run a list of shell commands on the GPUs of one SLURM allocation, several at a time per GPU.

The revision experiments are many small jobs (one fold each, 96 px ResNet-50 or frozen probes) that use a fraction
of an 80 GB A100. This launcher keeps `--per_gpu` commands running on every visible GPU. The task file is re-read
whenever a slot is free, so tasks can be appended while the queue runs. A task that finishes with exit code 0 is
appended to <tasks>.done and skipped on a resubmit, so a cancelled or timed-out allocation resumes where it stopped.
The queue exits when every task is finished and either <tasks>.close exists or no new task has appeared for
--idle_exit minutes. Each task's output goes to logs/queue/<crc32 of the command>.log.

    python scripts/slurm/gpu_queue.py TASKS.txt --per_gpu 3
"""
import argparse
import os
import subprocess
import sys
import time
import zlib


def read_tasks(path):
    if not os.path.exists(path):
        return []
    return [t.strip() for t in open(path) if t.strip() and not t.startswith("#")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks")
    ap.add_argument("--per_gpu", type=int, default=3)
    ap.add_argument("--logdir", default="logs/queue")
    ap.add_argument("--idle_exit", type=float, default=30.0, help="minutes without work before exiting")
    a = ap.parse_args()
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if g != ""]
    done_f = a.tasks + ".done"
    done = set(read_tasks(done_f))
    started = set()
    os.makedirs(a.logdir, exist_ok=True)
    print(f"{len(gpus)} GPU(s) x {a.per_gpu}", flush=True)
    slots = {(g, k): None for g in gpus for k in range(a.per_gpu)}
    n_fail, last_work = 0, time.time()
    while True:
        for key, cur in slots.items():
            if cur is None:
                continue
            proc, task, t0, lf = cur
            rc = proc.poll()
            if rc is None:
                continue
            lf.close()
            if rc == 0:
                with open(done_f, "a") as f:
                    f.write(task + "\n")
                done.add(task)
            else:
                n_fail += 1
            print(f"{time.strftime('%H:%M:%S')} rc={rc} {time.time() - t0:.0f}s gpu{key[0]} {task}", flush=True)
            slots[key] = None
        free = [k for k, v in slots.items() if v is None]
        if free:
            todo = [t for t in read_tasks(a.tasks) if t not in done and t not in started]
            for key, task in zip(free, todo):
                lf = open(os.path.join(a.logdir, f"{zlib.crc32(task.encode()):010d}.log"), "a")
                lf.write(f"### {task}\n")
                lf.flush()
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=key[0])
                proc = subprocess.Popen(task, shell=True, stdout=lf, stderr=subprocess.STDOUT, env=env)
                slots[key] = (proc, task, time.time(), lf)
                started.add(task)
                print(f"{time.strftime('%H:%M:%S')} start gpu{key[0]} {task}", flush=True)
        busy = any(v is not None for v in slots.values())
        if busy:
            last_work = time.time()
        elif os.path.exists(a.tasks + ".close") or time.time() - last_work > a.idle_exit * 60:
            break
        time.sleep(5)
    print(f"all done, failures={n_fail}", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
