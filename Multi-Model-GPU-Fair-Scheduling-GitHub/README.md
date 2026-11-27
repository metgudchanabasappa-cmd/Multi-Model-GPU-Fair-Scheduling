# Multi-Model GPU Inference with Fair Scheduling

A Python/OpenVINO prototype that compares FCFS, Round Robin (RR) and Weighted Round Robin (WRR) request selection for three synthetic neural-network models, with CSV experiment outputs and a Streamlit dashboard.

## Project scope

- Three deterministic, randomly initialized OpenVINO benchmark networks.
- Per-model request queues protected by a shared lock.
- FCFS, RR and WRR scheduling policies.
- Sequential inference engine targeting OpenVINO `GPU`.
- Separate asynchronous wrapper using `ov.AsyncInferQueue`.
- Experiment results stored as CSV and visualized with Streamlit/Plotly.

**Important:** These models are synthetic benchmark networks, not pretrained application models. The sequential experiments use one scheduler worker. `GPU.0` was the execution device reported in the original development environment (Intel Iris Xe). A fresh clone must verify its own OpenVINO device support.

## Hardware used for the recorded experiments

- HP Pavilion x360
- Intel Core i7-1355U
- 16 GB RAM
- Intel Iris Xe integrated graphics
- OpenVINO reported execution device: `GPU.0`
- Python 3.13.15
- OpenVINO 2026.4.1

Results are hardware-, runtime- and workload-specific. Do not interpret host-side inference-call durations as isolated GPU kernel time. Asynchronous submission-to-callback duration includes host/runtime overhead. Multiple outstanding requests do not prove simultaneous GPU kernel execution.

## Repository layout

```text
backend/
  models/model_factory.py
  inference/request_manager.py
  inference/inference_engine.py
  inference/async_inference_engine.py
  scheduler/scheduler.py
experiments/
  high_contention_repeated_trials.py
dashboard/
  app.py
results/
  fairness_stress_results.csv
  realistic_arrival_results.csv
  sustained_load_results.csv
  fair_scheduling_comparison.csv
  high_contention_summary_recorded.csv
docs/screenshots/
  terminal_high_contention_summary.png
  terminal_sustained_load.png
```

## Setup (Windows PowerShell)

```powershell
git clone <YOUR_REPOSITORY_URL>
cd Multi-Model-GPU-Fair-Scheduling

py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use this for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Verify OpenVINO devices

```powershell
python -c "import openvino as ov; print(ov.Core().available_devices)"
```

The original development machine reported `GPU.0`. If your system has no OpenVINO GPU plugin or supported Intel GPU, use `InferenceEngine(device="CPU")` for a CPU-only functional check. CPU results are not comparable to the recorded GPU results.

## Run the repeated high-contention experiment

```powershell
python -m experiments.high_contention_repeated_trials
```

This script runs five trials per scheduler and writes fresh local files:
- `results/high_contention_repeated_trials.csv`
- `results/high_contention_summary.csv`

The committed `high_contention_summary_recorded.csv` preserves the aggregate values reported from the original project run. The individual trial-level raw measurements were not available when this repository package was assembled, so they are intentionally not fabricated.

## Run the dashboard

```powershell
streamlit run dashboard/app.py
```

## Recorded results

Five repeated high-contention trials per algorithm; 1,500 requests per trial:

| Metric | FCFS | Round Robin | Weighted RR |
|---|---:|---:|---:|
| Mean throughput (req/s) | 2976.9485 | 2911.7505 | 2940.5438 |
| Throughput std. dev. | 128.4728 | 93.0515 | 102.6804 |
| Mean waiting (ms) | 252.8783 | 261.7201 | 254.2732 |
| Mean execution-call time (ms) | 0.2493 | 0.2540 | 0.2534 |
| Mean maximum sampled queue | 1488.0 | 1491.6 | 1489.4 |

All 15 runs completed all 1,500 requests with zero reported failures: 22,500 successful requests in aggregate.

### Other recorded experiments

- Fairness stress test (first 40 decisions): FCFS A/B/C = 40/0/0; RR = 14/13/13; WRR (2:1:1) = 20/10/10.
- Sustained load: 450 requests per scheduler, zero failures; throughput FCFS 394.43, RR 395.30, WRR 398.59 req/s.
- Realistic arrival workload: 70 requests per scheduler, zero failures; measured throughput was approximately 69 req/s.
- Initial benchmark included sequential and asynchronous modes; see `results/fair_scheduling_comparison.csv`.

## Terminal output images

Images in `docs/screenshots/` are **recreated terminal-style figures based on console results shared during development**, not raw screenshots captured directly from the user's PowerShell session. Use them as report illustrations, or replace them with genuine screenshots from your own local run before claiming they are direct captures.

## GitHub upload

1. Create a new empty repository on GitHub.
2. Extract this ZIP locally.
3. Open PowerShell in the extracted folder.
4. Run:

```powershell
git init
git add .
git commit -m "Initial project: multi-model GPU fair scheduling"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPOSITORY>.git
git push -u origin main
```

Replace the placeholders with your GitHub username and repository name.

## Limitations

- Synthetic randomly initialized networks; no task accuracy is evaluated.
- Single scheduler worker in sequential experiments.
- Queue scheduling policy is implemented at the application level; OpenVINO/device plugin controls actual device execution.
- The repeated-trial algorithm order was fixed rather than randomized.
- Queue sampling can miss very brief spikes between sampling intervals.
- The recorded benchmark values are specific to the original laptop/runtime/workload.

## Team

Team 6  
- Chanabasappa Metgud
- Jayapal Mukre
- Amyogh Loni
- Sammed Patil

Institution: KLE TECHNOLOGICAL UNIVERSITY  
Guide: Shrusti Mam
