"""Generate synthetic training data for ML models"""
import random
import numpy as np
import pandas as pd
import os


def generate(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic IELTS student data for model training.
    
    Features generated:
        - 4 skill scores (reading, listening, writing, speaking)
        - attendance_rate, days_enrolled
        - target_band, score_velocity
        - exam_type (ielts/cefr one-hot)
    
    Labels:
        - predicted_band_3m: predicted band 3 months out
        - weeks_to_target: estimated weeks to reach target
        - cluster: student cluster (0-4)
    """
    random.seed(seed)
    np.random.seed(seed)
    
    records = []
    
    for _ in range(n):
        exam_type = random.choice(["ielts", "cefr"])
        target = random.choice([4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0])
        base = target - random.uniform(0.5, 2.5)
        base = max(1.0, base)
        
        # Skills — writing and speaking typically lower
        reading = np.clip(base + np.random.normal(0.2, 0.5), 0, 9)
        listening = np.clip(base + np.random.normal(0.1, 0.4), 0, 9)
        writing = np.clip(base + np.random.normal(-0.3, 0.5), 0, 9)
        speaking = np.clip(base + np.random.normal(-0.2, 0.5), 0, 9)
        
        # Round to 0.5
        reading = round(reading * 2) / 2
        listening = round(listening * 2) / 2
        writing = round(writing * 2) / 2
        speaking = round(speaking * 2) / 2
        
        attendance = np.random.beta(5, 2) * 100
        days = random.randint(14, 180)
        velocity = np.random.normal(0.12, 0.06)  # band/month improvement
        velocity = max(-0.1, velocity)
        
        # Labels
        avg_score = np.mean([reading, listening, writing, speaking])
        predicted_3m = min(9.0, avg_score + velocity * 3 * (attendance / 100))
        predicted_3m = round(predicted_3m * 2) / 2
        
        gap = max(0, target - avg_score)
        if velocity > 0 and attendance > 20:
            weeks_raw = (gap / max(velocity * (attendance / 100), 0.01)) * 4.33
        else:
            weeks_raw = gap * 16  # ~16 weeks per band
        weeks_to_target = max(1, min(104, round(weeks_raw)))  # cap at 2 years
        
        # Cluster based on skill pattern
        skill_std = np.std([reading, listening, writing, speaking])
        productive_avg = np.mean([writing, speaking])
        receptive_avg = np.mean([reading, listening])
        
        if skill_std < 0.3:
            cluster = 0  # balanced
        elif receptive_avg - productive_avg > 1.0:
            cluster = 1  # receptive dominant
        elif productive_avg - receptive_avg > 1.0:
            cluster = 2  # productive dominant
        elif writing < avg_score - 0.8:
            cluster = 3  # writing gap
        else:
            cluster = 4  # moderate imbalance
        
        records.append({
            "reading": reading,
            "listening": listening,
            "writing": writing,
            "speaking": speaking,
            "attendance_rate": round(attendance, 1),
            "days_enrolled": days,
            "target_band": target,
            "score_velocity": round(velocity, 4),
            "exam_type_ielts": 1 if exam_type == "ielts" else 0,
            "exam_type_cefr": 1 if exam_type == "cefr" else 0,
            # Labels
            "predicted_band_3m": predicted_3m,
            "weeks_to_target": weeks_to_target,
            "cluster": cluster,
        })
    
    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    output_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(output_dir, exist_ok=True)
    
    df = generate(n=5000)
    output_path = os.path.join(output_dir, "synthetic_data.csv")
    df.to_csv(output_path, index=False)
    
    print(f"Generated {len(df)} records -> {output_path}")
    print(f"\nFeature stats:")
    print(df.describe().round(2))
    print(f"\nCluster distribution:")
    print(df["cluster"].value_counts().sort_index())
