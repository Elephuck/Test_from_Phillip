"""
agent_bridge.py
===============
Connects Phase B model predictions → Phase C Agent in a live inference loop.

Usage:
    python agent_bridge.py                      # run on latest data
    python agent_bridge.py --simulate           # replay the last N rows of df_labeled
"""

import argparse
import numpy as np
import torch
import joblib
from datetime import datetime

# Phase B imports
from train_model_p2_v2 import CNNGRUHealth, create_sequences

# Phase C imports
from agent_ds import MachineState, PLCInterface, FactoryAgent, run_scenario

FEATURE_COLS = [
    'vibration_rms_mean', 'vibration_rms_max', 'vibration_rms_std',
    'temperature_c_mean', 'temperature_c_max',
    'power_draw_w_mean',  'operational_rpm_mean', 'operational_rpm_std',
    'vibration_rms_mean_trend_1h', 'vibration_rms_mean_trend_6h',
    'vibration_delta',    'power_per_rpm',
    'energy_tariff_high', 'backlog_high',
]

WINDOW_SIZE = 36


def health_score_to_state(score: float) -> str:
    if   score >= 0.85: return "OPTIMAL"
    elif score >= 0.60: return "CAUTION"
    elif score >= 0.30: return "WARNING"
    else:               return "CRITICAL"


def load_model_and_scaler(model_dir: str = "models"):
    scaler = joblib.load(f"{model_dir}/feature_scaler.pkl")

    # infer input size from scaler
    input_size = scaler.n_features_in_
    model = CNNGRUHealth(input_size=input_size, hidden_size=128, dropout=0.3)
    model.load_state_dict(
        torch.load(f"{model_dir}/best_cnn_gru_model.pt", map_location="cpu")
    )
    model.eval()
    return model, scaler


def predict_health(model, scaler, window: np.ndarray) -> float:
    """
    window: (WINDOW_SIZE, n_features) float32 array
    Returns health_score in [0, 1].
    """
    n_features = window.shape[1]
    scaled = scaler.transform(window).reshape(1, WINDOW_SIZE, n_features)
    x = torch.tensor(scaled, dtype=torch.float32)
    with torch.no_grad():
        score = model(x).item()
    return float(np.clip(score, 0.0, 1.0))


def build_machine_state(row, health_score: float) -> MachineState:
    """Build a MachineState from a DataFrame row + predicted health score."""
    return MachineState(
        timestamp=str(row.name),
        health_score=health_score,
        health_state=health_score_to_state(health_score),
        vibration_rms=float(row.get('vibration_rms_mean', 0)),
        temperature_c=float(row.get('temperature_c_mean', 0)),
        power_draw_w=float(row.get('power_draw_w_mean', 0)),
        spindle_rpm=float(row.get('operational_rpm_mean', 3600)),
        feed_rate=300.0,          # default — would come from PLC in production
        coolant_pressure=75.0,    # default
        energy_tariff="High" if row.get('energy_tariff_high', 0) == 1 else "Low",
        production_backlog="High" if row.get('backlog_high', 0) == 1 else "Low",
    )


def simulate_on_dataset(n_samples: int = 5):
    """
    Replay the last n_samples windows from the processed dataset,
    run the agent on each, and print results.
    """
    from data_process_p1_v2 import data_process

    print("Loading data...")
    df = data_process()

    print("Loading model & scaler...")
    model, scaler = load_model_and_scaler()

    features = df[FEATURE_COLS].values.astype(np.float32)
    rows     = df.iloc[WINDOW_SIZE:]   # aligned with sequences

    # Pick evenly spaced samples across the timeline
    indices = np.linspace(0, len(features) - WINDOW_SIZE - 1, n_samples, dtype=int)

    for idx in indices:
        window       = features[idx : idx + WINDOW_SIZE]
        health_score = predict_health(model, scaler, window)
        row          = rows.iloc[idx]
        state        = build_machine_state(row, health_score)

        scenario_name = (
            f"[t={idx}] health={health_score:.3f} ({state.health_state}) | "
            f"energy={state.energy_tariff} backlog={state.production_backlog}"
        )
        run_scenario(scenario_name, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true",
                        help="Replay last N windows from the dataset")
    parser.add_argument("--n", type=int, default=5,
                        help="Number of simulation steps (default 5)")
    args = parser.parse_args()

    if args.simulate:
        simulate_on_dataset(n_samples=args.n)
    else:
        # Single live inference demo using a hardcoded state
        # (replace with real PLC read in production)
        print("Running single live demo scenario...")
        from agent_ds import run_scenario, MachineState
        run_scenario(
            "Live inference demo — High Energy + High Backlog",
            MachineState(
                timestamp=datetime.now().isoformat(),
                health_score=0.72,
                health_state="CAUTION",
                vibration_rms=8.5,
                temperature_c=78.0,
                power_draw_w=2100.0,
                spindle_rpm=3600.0,
                feed_rate=300.0,
                coolant_pressure=75.0,
                energy_tariff="High",
                production_backlog="High",
            ),
        )