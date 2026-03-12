# Autonomous Factory Tuner — MCH-ALPHA-01

An end-to-end closed-loop AI system for predictive maintenance and autonomous parameter optimization of CNC machine **MCH-ALPHA-01**. The system ingests raw 1-second sensor telemetry, engineers time-series features, predicts machine health with a deep learning model, and deploys an LLM-powered agent to autonomously optimize machine setpoints in real time — balancing energy cost, production backlog, and mechanical safety.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Dataset](#dataset)
- [Pipeline Architecture](#pipeline-architecture)
- [Phase A — Data Engineering & ETL](#phase-a--data-engineering--etl)
- [Phase B — Deep Learning Health Predictor](#phase-b--deep-learning-health-predictor)
- [Phase C — AI Optimization Agent](#phase-c--ai-optimization-agent)
- [Bridge — Live Inference Loop](#bridge--live-inference-loop)
- [Running the System](#running-the-system)
- [Output Files](#output-files)
- [Machine Specifications & Safety Limits](#machine-specifications--safety-limits)
- [Key Design Decisions](#key-design-decisions)

---

## Project Overview

| Phase | File | Role |
|-------|------|------|
| A — ETL | `data_process_p1_v2.py` | Clean raw telemetry, engineer features, join business constraints, generate health score labels |
| B — Model | `train_model_p2_v2.py` | Train a CNN-GRU model to predict health score from sensor windows |
| C — Agent | `agent_ds.py` | LLM agent that reads machine state and issues optimized PLC commands |
| Bridge | `agent_bridge.py` | Connect Phase B predictions to Phase C in a live or simulated inference loop |

---

## Repository Structure

```
machine_optimize_test/
├── src/
│   ├── data_process_p1_v2.py       # Phase A: ETL + labelling
│   ├── train_model_p2_v2.py        # Phase B: CNN-GRU training
│   ├── agent_ds.py                 # Phase C: LLM agent (DeepSeek backend)
│   └── agent_bridge.py             # Bridge: Phase B → C live inference
│
├── factory_data/
│   ├── MCH-ALPHA-01_telemetry.csv
│   ├── MCH-ALPHA-01_maintenance.csv
│   └── external_constraints.csv
│
├── models/                         # Auto-generated after Phase B
│   ├── best_cnn_gru_model.pt
│   └── feature_scaler.pkl
│
├── agent_trace.log                 # Agent Chain-of-Thought trace (auto-generated)
├── health_score_fixed.png          # Label verification plot (auto-generated)
└── prediction_vs_truth.png         # Model evaluation plot (auto-generated)
```

---

## Environment Setup

**Python version:** 3.9+

```bash
pip install torch numpy pandas scikit-learn joblib matplotlib openai
```

Configure your LLM API key. The agent uses a DeepSeek-compatible OpenAI endpoint:

```python
# in agent_ds.py, inside FactoryAgent.__init__()
self.client = openai.OpenAI(
    api_key="YOUR_API_KEY",
    base_url="https://api.deepseek.com/v1"
)
```

---

## Dataset

Place the following three CSV files under `factory_data/`:

| File | Description |
|------|-------------|
| `MCH-ALPHA-01_telemetry.csv` | 30 days of 1-second sensor readings: `vibration_rms`, `temperature_c`, `power_draw_w`, `operational_rpm`. Index column: `timestamp`. |
| `MCH-ALPHA-01_maintenance.csv` | Maintenance event log. Column `event_type` contains `start_of_service`, `routine_maintenance`, and `critical_failure`. |
| `external_constraints.csv` | Hourly business constraints: `energy_tariff` (High/Low) and `production_backlog` (High/Low). Index column: `timestamp`. |

---

## Pipeline Architecture

```
  ┌──────────────────────────────────────────────┐
  │              factory_data/                   │
  │  telemetry.csv  maintenance.csv  constraints │
  └─────────────────────┬────────────────────────┘
                        │
                        ▼
         ┌──────────────────────────┐
         │      Phase A  (ETL)      │
         │  clean_telemetry()       │
         │  resample_and_feature_   │
         │    engineer()  → 5-min   │
         │  join_constraints()      │
         │  label_health_score()    │
         └──────────────┬───────────┘
                        │  df_labeled
                        │  ~8 600 rows × 16 features
                        ▼
         ┌──────────────────────────┐
         │      Phase B  (Model)    │
         │  Stratified split        │
         │  Oversample degradation  │
         │  StandardScaler (train)  │
         │  CNN-GRU → health ∈[0,1] │
         │  Save .pt + .pkl         │
         └──────────────┬───────────┘
                        │  health_score (float)
                        ▼
         ┌──────────────────────────┐
         │  Bridge (agent_bridge)   │
         │  load model + scaler     │
         │  predict_health()        │
         │  build_machine_state()   │
         └──────────────┬───────────┘
                        │  MachineState
                        ▼
         ┌──────────────────────────┐
         │      Phase C  (Agent)    │
         │  LLM reasoning (CoT)     │
         │  tool calling loop       │
         │  apply_physical_rules()  │
         │  guardrail_clip()        │
         │  PLCInterface.set_*()    │
         └──────────────────────────┘
```

---

## Phase A — Data Engineering & ETL

**File:** `data_process_p1_v2.py`  
**Entry point:** `data_process()` — returns the fully labelled DataFrame.

### Step 1 — Data Loading (`get_factory_data`)

Reads all three CSVs with `parse_dates`, sets `timestamp` as the index for telemetry and constraints. Uses path resolution relative to the script location so the code works regardless of the working directory.

### Step 2 — Cleaning (`clean_telemetry`)

- **Missing values:** `ffill(limit=60)` then `bfill(limit=60)` — gaps up to 60 seconds are interpolated; longer outages surface as NaN for downstream handling.
- **Physical range clipping:**

  | Sensor | Valid Range |
  |--------|-------------|
  | `vibration_rms` | 0 – 50 |
  | `temperature_c` | 0 – 150 °C |
  | `power_draw_w` | 800 – 3 000 W |
  | `operational_rpm` | 0 – 4 500 RPM |

- **Spike removal:** Rolling Z-score filter (window = 60 s, threshold = 4.0σ) on `vibration_rms` and `power_draw_w`. Spikes are replaced with the rolling median. Uses `center=False` to prevent future data from influencing the current spike detection window.

### Step 3 — Resampling & Feature Engineering (`resample_and_feature_engineer`)

Aggregates 1-second data to **5-minute windows** (288 rows/day → ~8 640 rows/30 days):

| Feature Group | Generated Columns |
|---------------|-------------------|
| Vibration | `vibration_rms_mean`, `vibration_rms_max`, `vibration_rms_std` |
| Temperature | `temperature_c_mean`, `temperature_c_max` |
| Power | `power_draw_w_mean`, `power_draw_w_sum` |
| RPM | `operational_rpm_mean`, `operational_rpm_std` |
| Rolling trends | `vibration_rms_mean_trend_1h` (12-step), `_trend_6h` (72-step) |
| EWM | `vibration_rms_mean_ewm`, `temperature_c_mean_ewm` |
| Derived | `vibration_delta` (1-step diff of mean), `power_per_rpm` (efficiency proxy) |

All rolling and EWM operations use `center=False` (the default) — strictly causal, no future leakage.

### Step 4 — Joining External Constraints (`join_constraints`)

Uses `pd.merge_asof(direction='backward', tolerance=pd.Timedelta('1h'))` to attach the most recent hourly energy tariff and production backlog record to each 5-minute telemetry row. The backward direction guarantees only information available *before* each timestamp is used. Two binary indicator columns are added: `energy_tariff_high` and `backlog_high`.

### Step 5 — Health Score Labelling (`label_health_score`)

> **Why not a simple RUL decay?**  
> A time-only label (e.g. linear or exponential decay from t=0) creates a target that is perfectly predictable from the timestamp alone. The model learns to track elapsed time rather than sensor patterns, producing near-zero validation loss at Epoch 0 and R² ≈ −51 on the test set.

The sensor-driven segmented label divides the timeline into three periods:

**Normal period** (`t < failure_time − 72 h`)
```
sensor_penalty = 0.6 × robust_scale(vibration) + 0.4 × robust_scale(temperature)
health         = 1.0 − 0.15 × sensor_penalty        → range [0.85, 1.0]
```
`robust_scale` normalizes each sensor to [0, 1] using its 5th–95th percentile range, making the label resilient to extreme outliers. The model must learn real sensor patterns to reproduce this label.

**Degradation period** (`failure_time − 72 h ≤ t ≤ failure_time`)
```
linear_decay  = 1.0 − elapsed_seconds / total_seconds    (1.0 → 0.0)
accel_factor  = 1.0 + 0.3 × (0.6 × vib_excess + 0.4 × temp_excess)
health        = 0.85 × (linear_decay ^ accel_factor)     (0.85 → 0.0)
```
Sensors exceeding their normal 95th-percentile reference values accelerate the decay, making the critical pre-failure window more distinguishable from early-stage degradation.

**Post-failure period**: `health = 0.0`

Expected label statistics after applying this design:

| Metric | Expected Value |
|--------|---------------|
| Normal period mean | ~0.92 |
| Degradation period mean | ~0.35 |
| Degradation ratio | ~10–15% |
| Distribution shape | Bimodal (peak near 1.0, spread across 0–0.85) |

---

## Phase B — Deep Learning Health Predictor

**File:** `train_model_p2_v2.py`  
**Entry point:** `main()`

### Input

**Window size:** 36 steps × 5 min = **3 hours of history**  
**Feature count:** 14 columns (see list in `feature_cols` within `main()`)

### Sequence Generation (`create_sequences`)

Sliding window with step=1. For each window starting at index `i`, the target is the health score at `i + window_size`. The `is_degrading` flag is preserved alongside each sample for stratified splitting.

### Stratified Split (`time_series_split_stratified`)

With a simple chronological 70/15/15 split on 30 days of data where failure occurs at the end, nearly all degradation samples land in the test set. The stratified split separates normal and degradation indices independently, splits each group chronologically at 70/15/15, then recombines — guaranteeing every split contains degradation examples.

```
Train: ~6 000 rows  (degradation: ~10%)
Val  :   ~900 rows  (degradation: ~10%)
Test :   ~900 rows  (degradation: ~10%)
```

### Degradation Oversampling (`oversample_degradation`)

Degradation sequences account for ~10% of training data. Without rebalancing, the model minimizes loss by predicting the healthy mean (~0.92). Degradation windows are repeated **5×** in the training set, raising the effective degradation ratio to ~37%, then the full set is randomly shuffled (safe because temporal ordering within the oversampled copies is no longer meaningful).

### Model Architecture — `CNNGRUHealth`

```
Input  (B, 36, 14)
   │
   ├─ permute → (B, 14, 36)
   │
   ▼
Conv1d(14→64, k=3, pad=1) + BatchNorm1d + ReLU   ┐
Conv1d(64→64, k=3, pad=1) + BatchNorm1d + ReLU   ┘  local pattern extraction
   │
   ├─ permute → (B, 36, 64)
   │
   ▼
GRU(64→128, 2 layers, dropout=0.3, batch_first=True)  long-range trend memory
   │
   └─ last hidden state  (B, 128)
   │
   ▼
Linear(128→64) → ReLU → Dropout(0.3)
Linear(64→16)  → ReLU
Linear(16→1)   → Sigmoid                              health score ∈ [0, 1]
```

The 1D-CNN extracts short-range local anomalies (sudden vibration spikes, power surges) within a few timesteps. The GRU captures the long-range degradation trajectory across the full 3-hour window. The Sigmoid output constrains predictions to [0, 1] without post-hoc clipping.

### Loss Function — `SegmentedLoss`

Standard MSE treats all health score values equally, which biases the model toward the dominant healthy region. `SegmentedLoss` applies per-zone weights:

| Health Zone | Score Range | MSE Weight |
|-------------|-------------|:----------:|
| OPTIMAL | > 0.85 | 1× |
| CAUTION / WARNING | 0.30 – 0.85 | 4× |
| CRITICAL | ≤ 0.30 | 8× |

### Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | AdamW, lr = 3e-4, weight_decay = 1e-3 |
| LR scheduler | CosineAnnealingLR (T_max = 50) |
| Gradient clipping | max_norm = 0.5 |
| Batch size | 128 |
| Max epochs | 200 |
| Early stopping patience | 30 epochs |
| Dropout | 0.3 (GRU inter-layer + FC head) |

### Feature Scaling

`StandardScaler` is fit **only on the balanced training set** and then applied to val and test sets. The fitted scaler is saved to `models/feature_scaler.pkl` and loaded by the bridge at inference time.

---

## Phase C — AI Optimization Agent

**File:** `agent_ds.py`  
**LLM backend:** DeepSeek (`deepseek-chat`) via `openai.OpenAI` with custom `base_url`

### Agent Decision Loop

```
MachineState
    │
    ▼
FactoryAgent.run()
    │
    ├── [Iteration 1] LLM calls get_machine_state + get_external_constraints
    ├── [Iteration 2] LLM reasons about constraints, calls set_* tools
    │                      │
    │                      ▼  _execute_tool()
    │                 apply_physical_rules()   ← rule-based pre-check
    │                 guardrail_clip()         ← numeric hard limits
    │                 PLCInterface.set_*()     ← write to machine state
    │
    └── [Iteration 3] No tool calls → LLM writes final summary → return
```

The agent runs a maximum of 10 iterations per decision cycle. The full reasoning trace (system prompt, tool calls, tool results, and CoT text) is appended to `agent_trace.log` at every iteration.

### Available Tools

| Tool | Parameters | Description |
|------|-----------|-------------|
| `get_machine_state` | — | Read all sensor readings and predicted health score |
| `get_external_constraints` | — | Read current energy tariff and production backlog |
| `set_spindle_rpm` | `value: float` | Set spindle speed (500 – 4 200 RPM) |
| `set_feed_rate` | `value: float` | Set feed rate (50 – 550 mm/min) |
| `set_coolant_pressure` | `value: float` | Set coolant pressure (20 – 100%) |
| `trigger_emergency_stop` | — | Halt machine immediately |

### Safety — Two Independent Guardrail Layers

Both layers run in plain Python and are **architecturally separate** from the LLM. They execute regardless of LLM output and cannot be bypassed through prompt manipulation.

**Layer 1 — Physical Correlation Rules** (`apply_physical_rules`)

Checked before every `set_*` command reaches the PLC:

```
health_state == "CRITICAL"    →  force emergency_stop, cancel all other commands
temperature_c > 85°C          →  cap feed_rate at current_feed_rate × 0.80
vibration_rms ≥ 12.0          →  force spindle_rpm ≤ 2 900
```

**Layer 2 — Numeric Hard Limits** (`guardrail_clip`)

```
value > emergency_limit       →  raise GuardrailViolation (command rejected entirely)
value > max_safe              →  clip to max_safe, log WARNING
value < min                   →  clip to min, log WARNING
```

### Energy / Production Decision Matrix

The system prompt encodes the following trade-off logic:

| Energy Tariff | Production Backlog | Recommended Strategy |
|:---:|:---:|---|
| High | Low | **Energy saving** — 2 800 RPM (−15% energy, −10% throughput) |
| High | High | **Balance** — ~3 200 RPM, moderate power draw |
| Low | High | **Throughput** — nominal RPM or above |
| Low | Low | **Health focus** — nominal, prioritize machine longevity |

### Health State Action Rules

| State | Score Range | Required Action |
|-------|-------------|----------------|
| OPTIMAL | 0.85 – 1.00 | Full nominal operation permitted |
| CAUTION | 0.60 – 0.84 | Reduce RPM 10–15%, verify coolant |
| WARNING | 0.30 – 0.59 | Spindle RPM must stay below 3 000 |
| CRITICAL | 0.00 – 0.29 | Emergency stop, immediate maintenance required |

### Built-in Demo Scenarios

| Label | health_score | vibration | temp | energy | backlog |
|-------|:---:|:---:|:---:|:---:|:---:|
| A — High Energy + High Backlog | 0.72 CAUTION | 8.5 | 78°C | High | High |
| B — WARNING + Vibration Spike | 0.45 WARNING | 15.2 | 91°C | Low | High |
| C — Low Energy + Low Backlog | 0.93 OPTIMAL | 3.2 | 65°C | Low | Low |
| D — CRITICAL → Emergency Stop | 0.18 CRITICAL | 24.5 | 110°C | High | Low |

---

## Bridge — Live Inference Loop

**File:** `agent_bridge.py`

Connects Phase B model predictions to the Phase C agent by converting raw DataFrame rows into typed `MachineState` objects.

### Key Functions

**`load_model_and_scaler(model_dir="models")`**  
Loads `best_cnn_gru_model.pt` and `feature_scaler.pkl`. Infers `input_size` from `scaler.n_features_in_` to avoid hardcoding the feature count. Sets the model to `eval()` mode to disable GRU dropout during inference.

**`predict_health(model, scaler, window)`**  
Accepts a `(36, 14)` float32 array, applies the training-time `StandardScaler`, runs a forward pass, and returns a float clipped to [0, 1].

**`build_machine_state(row, health_score)`**  
Merges the predicted health score with raw sensor values from a DataFrame row. `feed_rate` and `coolant_pressure` use nominal defaults since they are not in the telemetry dataset — in production these would be read directly from the PLC.

**`simulate_on_dataset(n_samples=5)`**  
Runs the full Phase A ETL pipeline, loads the trained model, then selects `n_samples` evenly-spaced time indices across the 30-day history using `np.linspace`. For each index, it builds a 36-step window, predicts health, constructs a `MachineState`, and triggers a full agent decision cycle.

---

## Running the System

### Phase A — ETL only

```bash
cd src
python data_process_p1_v2.py
```

Prints label verification statistics and saves `health_score_fixed.png`.

### Phase B — Train the model

```bash
python train_model_p2_v2.py
```

Trains the CNN-GRU, saves `models/best_cnn_gru_model.pt` and `models/feature_scaler.pkl`, and saves `prediction_vs_truth.png`.

### Phase C — Run the agent (demo scenarios)

```bash
python agent_ds.py
```

Runs all four built-in scenarios (A–D). Full reasoning trace is written to `agent_trace.log`.

### Bridge — Simulate agent on historical data

```bash
# Replay 5 evenly-spaced windows from the dataset
python agent_bridge.py --simulate --n 5

# Single live demo with a hardcoded CAUTION state
python agent_bridge.py
```

---

## Output Files

| File | Generated by | Contents |
|------|-------------|----------|
| `models/best_cnn_gru_model.pt` | Phase B | Model weights at the best validation loss checkpoint |
| `models/feature_scaler.pkl` | Phase B | `StandardScaler` fit on the training set |
| `health_score_fixed.png` | Phase A | Health score time series + distribution histogram |
| `prediction_vs_truth.png` | Phase B | Predicted vs ground-truth health score on the test set |
| `agent_trace.log` | Phase C | Full Chain-of-Thought log: reasoning text, tool calls, tool results, and final summaries |

---

## Machine Specifications & Safety Limits

### PLC Hard Limits

| Parameter | Min | Nominal | Max Safe | Emergency Limit |
|-----------|:---:|:-------:|:--------:|:---------------:|
| Spindle RPM | 500 | 3 600 | 4 200 | 4 500 |
| Feed Rate (mm/min) | 50 | 300 | 550 | 600 |
| Coolant Pressure (%) | 20 | 75 | 100 | 100 |
| Power Draw (W) | 800 | 1 200 | 2 500 | 3 000 |

Values between `max_safe` and `emergency_limit` are silently clipped with a logged warning. Values exceeding `emergency_limit` raise `GuardrailViolation` and the command is rejected entirely.

### Operational Efficiency Reference

- Running at **2 800 RPM** reduces energy consumption by **15%** compared to nominal (3 600 RPM), with only a **10% throughput loss**.
- **Vibration RMS** increases non-linearly above 4 000 RPM. Sustained operation in the Warning Zone accelerates tool wear significantly.
- **Temperature** is strongly correlated with feed rate. Exceeding 85°C requires at least a 20% feed rate reduction to protect the spindle.

---

## Key Design Decisions

**Sensor-driven labels vs. time-based RUL**  
A purely time-based label makes the target perfectly predictable from the timestamp, causing the model to learn position rather than sensor patterns. Symptoms are near-zero validation loss at Epoch 0 and R² ≈ −51 on the test set. The sensor-driven segmented label forces genuine feature learning — the model can only reproduce the label by understanding vibration and temperature dynamics.

**Stratified split vs. simple chronological split**  
A simple time split places nearly all degradation samples in the test set. The model trains on healthy data only and fails entirely at predicting degradation. Stratified splitting ensures all three sets contain degradation samples while preserving temporal ordering within each class group.

**Degradation oversampling**  
Without rebalancing the 9:1 healthy-to-degradation ratio, the model converges to predicting the healthy mean (~0.92). Repeating degradation sequences 5× raises the effective degradation ratio to ~37%, providing enough signal for the SegmentedLoss to drive meaningful gradient updates in the critical zone.

**CNN + GRU vs. pure GRU or Transformer**  
The 1D-CNN efficiently extracts short-range local anomalies (vibration spikes, power surges) within a few timesteps that a pure recurrent layer struggles to isolate. The GRU captures the longer-range degradation trend across the full 3-hour window. A Transformer would be significantly heavier for this sequence length (36 steps) and dataset size without a demonstrated quality benefit.

**Two-layer guardrail vs. single limit check**  
Layer 1 (physical rules) catches domain-specific violations that numeric limits alone cannot express — for example, a feed rate that is numerically safe but dangerous given the current temperature. Layer 2 (numeric clipping) handles any remaining out-of-range LLM outputs. Together they provide defense-in-depth that is independent of model quality and cannot be bypassed by prompt manipulation.

**LLM tool calling vs. pure rule engine for Phase C**  
A rule engine handles only pre-specified scenario combinations. The LLM agent reasons about novel intersections of constraints (e.g. CAUTION health + HIGH energy tariff + HIGH production backlog simultaneously) and produces explicitly justified, context-aware decisions. The guardrail layer ensures physical safety without constraining the flexibility of the reasoning layer.
