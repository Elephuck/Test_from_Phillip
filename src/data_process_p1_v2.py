import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# get data path
def get_factory_data():
    current_file = os.path.abspath(__file__)
    current_dir = os.path.dirname(current_file)
    parent_dir = os.path.dirname(current_dir)
    telemetry_path = os.path.join(parent_dir, 'factory_data', 'MCH-ALPHA-01_telemetry.csv')
    maintenance_path = os.path.join(parent_dir, 'factory_data', 'MCH-ALPHA-01_maintenance.csv')
    constraints_path = os.path.join(parent_dir, 'factory_data', 'external_constraints.csv')

    telemetry = pd.read_csv(telemetry_path, 
                            parse_dates=['timestamp'], index_col='timestamp')
    maintenance = pd.read_csv(maintenance_path,
                            parse_dates=['timestamp'])
    constraints = pd.read_csv(constraints_path,
                            parse_dates=['timestamp'], index_col='timestamp')
    return telemetry, maintenance, constraints

def clean_telemetry(df):
    # missing values process: padded time of 60 seconds.
    df = df.ffill(limit=60).bfill(limit=60)
    
    # Threshold filtering limit
    physical_limits = {
        'vibration_rms': (0, 50),
        'temperature_c': (0, 150),
        'power_draw_w': (800, 3000),  
        'operational_rpm': (0, 4500),
    }
    for col, (lo, hi) in physical_limits.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)
    
    # Statistical methods for filtering spike noise (rolling Z-score)
    # FIX: center=False to avoid future data leakage
    def remove_spikes(series, window=60, threshold=4.0):
        rolling_mean = series.rolling(window, center=False, min_periods=1).mean()
        rolling_std  = series.rolling(window, center=False, min_periods=1).std()
        z_score = (series - rolling_mean) / (rolling_std + 1e-8)
        spike_mask = z_score.abs() > threshold
        median = series.rolling(window, center=False, min_periods=1).median()
        series = series.copy()
        series[spike_mask] = median[spike_mask]
        return series
    
    for col in ['vibration_rms', 'power_draw_w']:
        if col in df.columns:
            df[col] = remove_spikes(df[col])
    
    return df

def resample_and_feature_engineer(df, freq='5min'):
    agg_rules = {
        'vibration_rms': ['mean', 'max', 'std'],   
        'temperature_c': ['mean', 'max'],            
        'power_draw_w':  ['mean', 'sum'],            
        'operational_rpm': ['mean', 'std'],           
    }
    
    resampled = df.resample(freq).agg(agg_rules)
    resampled.columns = ['_'.join(col) for col in resampled.columns]
    
    # FIX: All rolling windows use center=False (default) — no future leakage
    for col in ['vibration_rms_mean', 'temperature_c_mean']:
        resampled[f'{col}_trend_1h'] = resampled[col].rolling(12, min_periods=1).mean()
        resampled[f'{col}_trend_6h'] = resampled[col].rolling(72, min_periods=1).mean()
        resampled[f'{col}_ewm']      = resampled[col].ewm(span=12).mean()
    
    resampled['vibration_delta'] = resampled['vibration_rms_mean'].diff()
    resampled['power_per_rpm'] = (
        resampled['power_draw_w_mean'] / (resampled['operational_rpm_mean'] + 1e-8)
    )
    
    resampled.dropna(inplace=True)
    return resampled

def join_constraints(telemetry_5min, constraints):
    tel = telemetry_5min.reset_index()
    con = constraints.reset_index()
    
    tel = tel.sort_values('timestamp')
    con = con.sort_values('timestamp')
    
    merged = pd.merge_asof(
        tel, con,
        on='timestamp',
        direction='backward',
        tolerance=pd.Timedelta('1h')
    )
    
    merged['energy_tariff_high'] = (merged['energy_tariff'] == 'High').astype(int)
    merged['backlog_high'] = (merged['production_backlog'] == 'High').astype(int)
    
    merged.set_index('timestamp', inplace=True)
    return merged


# ============================================================
# FIXED: Sensor-driven segmented health score label
# 
# Problems with the old label_rul():
#   1. health_score = f(time_only) — pure math curve, no sensor info
#      → Model only needs to learn "which timestep am I" to predict perfectly
#      → Causes val_loss≈0 at Epoch 0 and R²=-51 on test set
#   2. Exponential decay from t=0 → 90%+ samples have score < 0.2
#      → Extreme class imbalance, model collapses to predicting mean (~0.06)
#   3. center=True rolling windows leak future data into features
#
# Fix strategy:
#   - Normal period (before degradation_start): health stays 0.85~1.0,
#     fluctuates based on actual sensor readings (vibration + temperature)
#   - Degradation period (last `degradation_hours` before failure):
#     linear decline from 0.85 → 0, driven by time AND sensor anomaly
#   - Result: bimodal distribution, model must learn real sensor patterns
# ============================================================
def label_health_score(df, maintenance_df, degradation_hours=72):
    """
    Sensor-driven segmented health score label.

    Args:
        df: merged & resampled DataFrame with sensor features
        maintenance_df: maintenance log with event_type column
        degradation_hours: how many hours before failure = degradation period

    Returns:
        df with columns: health_score (0~1), is_degrading (0/1)
    """
    failure_time = maintenance_df[
        maintenance_df['event_type'] == 'critical_failure'
    ]['timestamp'].iloc[0]

    degradation_start = failure_time - pd.Timedelta(hours=degradation_hours)

    health = np.ones(len(df), dtype=float)

    # ----------------------------------------------------------
    # Normal period: health = 0.85 ~ 1.0, modulated by sensors
    # Use vibration + temperature to create realistic fluctuation
    # ----------------------------------------------------------
    normal_mask = df.index < degradation_start

    vib_col  = 'vibration_rms_mean'
    temp_col = 'temperature_c_mean'

    vib_normal  = df.loc[normal_mask, vib_col]
    temp_normal = df.loc[normal_mask, temp_col]

    # Normalize each sensor to [0, 1] using 5th/95th percentile (robust to outliers)
    def robust_scale(s):
        lo, hi = s.quantile(0.05), s.quantile(0.95)
        return ((s - lo) / (hi - lo + 1e-8)).clip(0, 1)

    vib_scaled  = robust_scale(vib_normal)
    temp_scaled = robust_scale(temp_normal)

    # Weighted combination: vibration has more weight (per spec: vib drives wear)
    sensor_penalty = 0.6 * vib_scaled + 0.4 * temp_scaled  # 0~1

    # Map to health range 0.85~1.0
    health[normal_mask] = 1.0 - 0.15 * sensor_penalty.values

    # ----------------------------------------------------------
    # Degradation period: linear decline 0.85 → 0
    # Also modulated by sensor anomaly severity
    # ----------------------------------------------------------
    degrade_mask = (df.index >= degradation_start) & (df.index <= failure_time)

    total_secs = (failure_time - degradation_start).total_seconds()
    elapsed    = np.array((df.index[degrade_mask] - degradation_start).total_seconds())

    # Base linear decline
    linear_decay = 1.0 - (elapsed / total_secs)  # 1.0 → 0.0

    # Sensor-driven acceleration: high vibration in degradation = faster decline
    vib_degrade  = df.loc[degrade_mask, vib_col]
    temp_degrade = df.loc[degrade_mask, temp_col]

    # Use global stats from normal period for reference
    vib_ref_max  = vib_normal.quantile(0.95)
    temp_ref_max = temp_normal.quantile(0.95)

    vib_excess  = ((vib_degrade  - vib_ref_max)  / (vib_ref_max  + 1e-8)).clip(0, 2)
    temp_excess = ((temp_degrade - temp_ref_max) / (temp_ref_max + 1e-8)).clip(0, 2)

    # Acceleration factor: sensors above normal range push health lower
    accel = 1.0 + 0.3 * (0.6 * vib_excess + 0.4 * temp_excess).values
    accelerated_decay = (linear_decay ** accel).clip(0, 1)

    health[degrade_mask] = 0.85 * accelerated_decay

    # Post-failure = 0
    health[df.index > failure_time] = 0.0

    df['health_score'] = np.clip(health, 0.0, 1.0)
    df['is_degrading'] = (df.index >= degradation_start).astype(int)

    return df


def verify_labels(df_labeled):
    """Quick sanity checks — run this before training."""
    hs = df_labeled['health_score']

    print("=" * 50)
    print("Label Verification")
    print("=" * 50)
    print(f"Health score range : [{hs.min():.4f}, {hs.max():.4f}]")
    print(f"Normal period mean : {hs[df_labeled['is_degrading']==0].mean():.4f}  (expect ~0.92)")
    print(f"Degradation mean   : {hs[df_labeled['is_degrading']==1].mean():.4f}  (expect ~0.35)")
    print(f"Degradation ratio  : {df_labeled['is_degrading'].mean():.1%}  (expect ~10-15%)")

    # Correlation check: sensors should correlate with health, but not too perfectly
    feature_cols = ['vibration_rms_mean', 'temperature_c_mean',
                    'power_draw_w_mean', 'operational_rpm_mean']
    available = [c for c in feature_cols if c in df_labeled.columns]
    corr = df_labeled[available + ['health_score']].corr()['health_score'].drop('health_score')
    print("\nSensor-Health correlations (should be |r| < 0.95):")
    print(corr.round(3))

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(df_labeled['health_score'].values, linewidth=0.8)
    degrade_start_idx = df_labeled['is_degrading'].argmax()
    axes[0].axvline(x=degrade_start_idx, color='red', linestyle='--', label='degradation start')
    axes[0].axhline(y=0.85, color='orange', linestyle=':', alpha=0.7, label='0.85 threshold')
    axes[0].set_title('Health Score over Time')
    axes[0].set_xlabel('Time step (5-min intervals)')
    axes[0].set_ylabel('Health Score')
    axes[0].legend()

    axes[1].hist(df_labeled['health_score'], bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_title('Health Score Distribution\n(expect bimodal: peak near 1.0 and spread 0~0.85)')
    axes[1].set_xlabel('Health Score')
    axes[1].set_ylabel('Count')

    print("\nPlot saved to health_score_fixed.png")


def data_process():
    telemetry, maintenance, constraints = get_factory_data()
    telemetry_clean = clean_telemetry(telemetry)
    telemetry_5min = resample_and_feature_engineer(telemetry_clean, freq='5min')
    df_merged = join_constraints(telemetry_5min, constraints)
    print(f"Merged length: {len(df_merged)}, missing values: {df_merged.isnull().sum().sum()}")

    # Use new sensor-driven label instead of pure-time RUL
    df_labeled = label_health_score(df_merged, maintenance, degradation_hours=72)

    verify_labels(df_labeled)

    return df_labeled


if __name__ == '__main__':
    df = data_process()
    plt.tight_layout()
    plt.savefig('health_score_fixed.png', dpi=120)
    plt.show()
    print(df)