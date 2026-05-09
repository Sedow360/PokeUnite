import numpy as np
import pandas as pd
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from db import engine
from sqlalchemy import text

np.random.seed(42)

ROLE_AFFINITY = {
    ("attacker", "attacker"): 0.7, ("attacker", "defender"): 0.8, ("attacker", "speedster"): 0.45, ("attacker", "support"): 0.75, ("attacker", "all-rounder"): 0.65,
    ("defender", "defender"): 0.4, ("defender", "speedster"): 0.6, ("defender", "support"): 0.5, ("defender", "all-rounder"): 0.7,
    ("speedster", "speedster"): 0.2, ("speedster", "support"): 0.4, ("speedster", "all-rounder"): 0.85,
    ("support", "support"): 0.1, ("support", "all-rounder"): 0.9,
    ("all-rounder", "all-rounder"): 0.8
}

def generate_synergy_outcomes():
    rows = []
    for (a1, a2), synergy in ROLE_AFFINITY.items():
        for _ in range(20):
            row = {
                "archetype_1": a1,
                "archetype_2": a2,
                "avg_aggression": round(np.random.uniform(0, 1), 3),
                "avg_response_time": round(np.random.uniform(0, 1), 3),
                "avg_clutch": round(np.random.uniform(0, 1), 3),
                "avg_comms": round(np.random.uniform(0, 1), 3),
                "avg_games": np.random.randint(1, 10000)
            }
            row["win"] = min(1.0, max(0.0,
                            0.7 * synergy +
                            0.2 * row["avg_aggression"] +
                            0.15 * row["avg_clutch"] +
                            0.2 * row["avg_comms"] +
                            0.05 * (row["avg_games"] / 10000)
                        ))
            rows.append(row)
    return pd.DataFrame(rows)

def generate_players():
    archetypes = ["Attacker", "Support", "Defender", "Speedster", "All-Rounder"]
    rows = []
    for i in range(200):
        archetype = np.random.choice(archetypes)
        stats = {
            "aggression": round(np.random.uniform(0, 1), 3),
            "response_time": round(np.random.uniform(0, 1), 3),
            "clutch": round(np.random.uniform(0, 1), 3),
            "comms": round(np.random.uniform(0, 1), 3),
            "games": np.random.randint(1, 10000)
        }
        rows.append({
            "username": f"player_{i+1}",
            "archetype": archetype,
            **stats,
            "embedding": [stats["aggression"], stats["response_time"], stats["clutch"], stats["comms"], stats["games"]]
        })
    return pd.DataFrame(rows)

def seed_db():
    synergy_df = generate_synergy_outcomes()
    players_df = generate_players()

    with engine.connect() as conn:
        for _, row in synergy_df.iterrows():
            conn.execute(text("""
                INSERT INTO synergy_outcomes (archetype_1, archetype_2, avg_aggression, avg_response_time, avg_clutch, avg_comms, avg_games, win)
                VALUES (:archetype_1, :archetype_2, :avg_aggression, :avg_response_time, :avg_clutch, :avg_comms, :avg_games, :win)
            """), row.to_dict())

        for _, row in players_df.iterrows():
            conn.execute(text("""
                INSERT INTO players (username, archetype, aggression, response_time, clutch, comms, games, embedding)
                VALUES (:username, :archetype, :aggression, :response_time, :clutch, :comms, :games, :embedding)
            """), {**row.to_dict(), "embedding": str(row["embedding"])})

        conn.commit()
    print("Data seeded.")

if __name__ == "__main__":
    seed_db()