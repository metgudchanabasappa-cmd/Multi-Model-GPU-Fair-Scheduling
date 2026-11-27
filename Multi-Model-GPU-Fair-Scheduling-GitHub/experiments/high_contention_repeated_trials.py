"""Five repeated high-contention trials per scheduler.

The workload and metric definitions mirror the recorded project experiment.
Run from the repository root after installing requirements and confirming
OpenVINO can compile to GPU on the host machine.
"""
import threading
import time
from pathlib import Path

import pandas as pd

from backend.inference.request_manager import RequestManager
from backend.inference.inference_engine import InferenceEngine
from backend.scheduler.scheduler import GPUScheduler

MODELS = ["Model_A", "Model_B", "Model_C"]
REQUEST_COUNTS = {"Model_A": 750, "Model_B": 450, "Model_C": 300}
INPUTS = {
    "Model_A": [1, 2, 3, 4],
    "Model_B": list(range(1, 9)),
    "Model_C": list(range(1, 17)),
}
WEIGHTS = {"Model_A": 2, "Model_B": 1, "Model_C": 1}


def jain_index(values):
    total = sum(values)
    squares = sum(value * value for value in values)
    return (total * total) / (len(values) * squares) if squares else 0.0


def run_experiment(algorithm, engine, trial):
    manager = RequestManager()
    scheduler = GPUScheduler(manager, WEIGHTS if algorithm == "WEIGHTED ROUND ROBIN" else None)
    selector = {
        "FCFS": scheduler.fcfs,
        "ROUND ROBIN": scheduler.round_robin,
        "WEIGHTED ROUND ROBIN": scheduler.weighted_round_robin,
    }[algorithm]

    producers_done = threading.Event()
    sampling_done = threading.Event()
    completed, failed, samples = [], [], []
    result_lock = threading.Lock()

    def producer(model):
        for _ in range(REQUEST_COUNTS[model]):
            manager.add_request(model, INPUTS[model])

    def monitor():
        while not sampling_done.is_set():
            with manager.queue_lock:
                samples.append(sum(len(q) for q in manager.queues.values()))
            time.sleep(0.001)

    def worker():
        while True:
            request = selector()
            with manager.queue_lock:
                empty = all(not q for q in manager.queues.values())
            if request is None:
                if producers_done.is_set() and empty:
                    break
                time.sleep(0.0005)
                continue
            try:
                result = engine.execute(request)
                with result_lock:
                    completed.append(result)
            except Exception as exc:
                with result_lock:
                    failed.append(str(exc))

    start = time.perf_counter()
    monitor_thread = threading.Thread(target=monitor)
    worker_thread = threading.Thread(target=worker)
    monitor_thread.start()
    worker_thread.start()

    producers = [
        threading.Thread(target=producer, args=(model,))
        for model in MODELS
    ]
    for thread in producers:
        thread.start()
    for thread in producers:
        thread.join()

    producers_done.set()
    worker_thread.join()
    sampling_done.set()
    monitor_thread.join()
    total_time = time.perf_counter() - start

    counts = {
        model: sum(1 for item in completed if item["model"] == model)
        for model in MODELS
    }
    waiting = [item["waiting_time_ms"] for item in completed]
    execution = [item["execution_time_ms"] for item in completed]
    queue_max = max(samples, default=0)
    queue_avg = sum(samples) / len(samples) if samples else 0.0
    equal_fairness = jain_index([counts[m] for m in MODELS])
    weighted_fairness = jain_index([counts[m] / WEIGHTS[m] for m in MODELS])

    return {
        "Trial": trial,
        "Algorithm": algorithm,
        "Completed": len(completed),
        "Failed": len(failed),
        "Model_A": counts["Model_A"],
        "Model_B": counts["Model_B"],
        "Model_C": counts["Model_C"],
        "Throughput": len(completed) / total_time,
        "Average_Waiting_ms": sum(waiting) / len(waiting) if waiting else 0,
        "Average_Execution_ms": sum(execution) / len(execution) if execution else 0,
        "Maximum_Queue_Length": queue_max,
        "Average_Sampled_Queue": queue_avg,
        "Jain_Equal_Fairness": equal_fairness,
        "Jain_Weighted_Fairness": weighted_fairness,
        "Total_Time_seconds": total_time,
    }


def main():
    print("HIGH-CONTENTION MULTI-MODEL INFERENCE")
    print("Five trials per scheduler; 1,500 requests per trial")
    engine = InferenceEngine()

    print("Warming up models...")
    from backend.inference.request_manager import Request
    for model in MODELS:
        engine.execute(Request(model, INPUTS[model]))
    print("Warm-up complete.")

    rows = []
    for trial in range(1, 6):
        print(f"\n######## TRIAL {trial}/5 ########")
        for algorithm in ["FCFS", "ROUND ROBIN", "WEIGHTED ROUND ROBIN"]:
            result = run_experiment(algorithm, engine, trial)
            rows.append(result)
            print(
                f"{algorithm}: completed={result['Completed']} "
                f"failed={result['Failed']} throughput={result['Throughput']:.2f} req/s "
                f"waiting={result['Average_Waiting_ms']:.2f} ms"
            )

    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/high_contention_repeated_trials.csv", index=False)

    metrics = [
        "Throughput", "Average_Waiting_ms", "Average_Execution_ms",
        "Maximum_Queue_Length", "Jain_Weighted_Fairness",
    ]
    summary = df.groupby("Algorithm")[metrics].agg(["mean", "std"]).round(4)
    summary.to_csv("results/high_contention_summary.csv")
    print("\nFIVE-TRIAL SUMMARY")
    print(summary.to_string())
    expected = sum(REQUEST_COUNTS.values())
    if df["Completed"].eq(expected).all() and df["Failed"].eq(0).all():
        print("\nSUCCESS: All 15 runs completed all requests.")
    else:
        print("\nWARNING: Some requests failed or remain incomplete.")


if __name__ == "__main__":
    main()
