"""
Synthetic Hospital ER Admission Dataset Generator.
Creates realistic triage, vital signs, and patient history records
for training and evaluating admission probability models.
"""

import os
import numpy as np
import pandas as pd


def generate_hospital_data(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic Emergency Department dataset."""
    rng = np.random.default_rng(seed)

    ages = np.clip(rng.normal(54, 20, n_samples).astype(int), 1, 95)
    gender = rng.choice(["Female", "Male", "Other"], n_samples, p=[0.49, 0.49, 0.02])
    arrival_mode = rng.choice(["Walk-in", "Ambulance", "Transfer"], n_samples, p=[0.62, 0.30, 0.08])
    chief_complaint = rng.choice(
        [
            "Chest Pain",
            "Shortness of Breath",
            "Abdominal Pain",
            "Fever/Infection",
            "Minor Injury",
            "Neurological",
            "Other",
        ],
        n_samples,
        p=[0.18, 0.16, 0.17, 0.15, 0.18, 0.08, 0.08],
    )
    triage_level = rng.choice([1, 2, 3, 4, 5], n_samples, p=[0.05, 0.18, 0.42, 0.25, 0.10])

    # Vital signs loosely correlated with triage severity
    systolic_bp = np.clip(rng.normal(130 - (3 - triage_level) * 6, 20, n_samples).round(0), 70, 220)
    diastolic_bp = np.clip((systolic_bp * rng.uniform(0.55, 0.70, n_samples)).round(0), 40, 130)
    heart_rate = np.clip(rng.normal(84 + (3 - triage_level) * 10, 16, n_samples).round(0), 40, 180)
    resp_rate = np.clip(rng.normal(17 + (3 - triage_level) * 2.5, 3.5, n_samples).round(0), 10, 42)
    spo2 = np.clip(rng.normal(96.5 + (triage_level - 3) * 1.4, 2.5, n_samples).round(1), 72.0, 100.0)
    temperature_c = np.clip(
        rng.normal(37.0 + np.where(chief_complaint == "Fever/Infection", 1.3, 0.0), 0.7, n_samples).round(1),
        35.0,
        41.5,
    )
    pain_score = np.clip(rng.integers(0, 11, n_samples) + (3 - triage_level), 0, 10)

    prior_er_visits_6m = rng.poisson(0.9, n_samples)
    chronic_conditions_count = np.clip(rng.poisson(1.2 + (ages > 60) * 1.3, n_samples), 0, 8)
    insurance_type = rng.choice(["Public", "Private", "Uninsured"], n_samples, p=[0.42, 0.46, 0.12])
    shift_time = rng.choice(["Day", "Evening", "Night"], n_samples, p=[0.45, 0.35, 0.20])

    # Latent admission probability logit
    logit = (
        -1.2
        + 0.032 * (ages - 50)
        + (3.2 - triage_level) * 0.95
        + (arrival_mode == "Ambulance") * 1.15
        + (arrival_mode == "Transfer") * 1.65
        + (chief_complaint == "Chest Pain") * 0.75
        + (chief_complaint == "Shortness of Breath") * 0.90
        + (chief_complaint == "Neurological") * 1.10
        + (chief_complaint == "Minor Injury") * (-1.35)
        + (spo2 < 93) * 1.45
        + (heart_rate > 110) * 0.65
        + (systolic_bp < 95) * 1.15
        + (systolic_bp > 180) * 0.65
        + (temperature_c > 38.5) * 0.55
        + 0.28 * chronic_conditions_count
        + 0.18 * prior_er_visits_6m
        + 0.05 * pain_score
        + rng.normal(0, 0.55, n_samples)
    )
    prob = 1 / (1 + np.exp(-logit))
    admitted = (rng.random(n_samples) < prob).astype(int)

    return pd.DataFrame({
        "age": ages,
        "gender": gender,
        "arrival_mode": arrival_mode,
        "chief_complaint": chief_complaint,
        "triage_level": triage_level,
        "systolic_bp": systolic_bp.astype(int),
        "diastolic_bp": diastolic_bp.astype(int),
        "heart_rate": heart_rate.astype(int),
        "respiratory_rate": resp_rate.astype(int),
        "spo2": spo2,
        "temperature_c": temperature_c,
        "pain_score": pain_score.astype(int),
        "prior_er_visits_6m": prior_er_visits_6m,
        "chronic_conditions_count": chronic_conditions_count,
        "insurance_type": insurance_type,
        "shift_time": shift_time,
        "admitted": admitted,
    })


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_hospital_data()
    out_path = os.path.join("data", "hospital_er_admissions.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} records to {out_path}")
