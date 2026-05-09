import os
import sys
import pickle
import numpy as np
from sqlalchemy import text

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from db import engine

# Stage 1: Role affinity map - defines compatible archetypes for retrieval
ROLE_AFFINITY = {
    ("attacker", "attacker"): 0.7, ("attacker", "defender"): 0.8, ("attacker", "speedster"): 0.45, ("attacker", "support"): 0.75, ("attacker", "all-rounder"): 0.65,
    ("defender", "defender"): 0.4, ("defender", "speedster"): 0.6, ("defender", "support"): 0.5, ("defender", "all-rounder"): 0.7,
    ("speedster", "speedster"): 0.2, ("speedster", "support"): 0.4, ("speedster", "all-rounder"): 0.85,
    ("support", "support"): 0.1, ("support", "all-rounder"): 0.9,
    ("all-rounder", "all-rounder"): 0.8
}

model_path = os.path.join(os.path.dirname(__file__), "..", "data", "model.pkl")
with open(model_path, "rb") as f:
    model = pickle.load(f)
le_path = os.path.join(os.path.dirname(__file__), "..", "data", "label_encoder.pkl")
with open(le_path, "rb") as f:
    le = pickle.load(f)


def get_recommendations(archetype: str, aggression: float, response_time: float, clutch: float, comms: float, games: int, top_k: int = 5):
    archetype = archetype.lower()
    embedding = [aggression, response_time, clutch, comms, games]

    compatible_roles = [a2 for (a1, a2), score in ROLE_AFFINITY.items() if a1 == archetype and score >= 0.4]
    if not compatible_roles:
        return {"error": f"No compatible roles defined for archetype '{archetype}'"}

    role_placeholders = ", ".join([f":role_{i}" for i in range(len(compatible_roles))])
    role_params = {f"role_{i}": role for i, role in enumerate(compatible_roles)}

    # Stage 1: pgvector similarity search within compatible archetypes
    with engine.connect() as conn:
        query = text(f"""
            SELECT id, username, archetype, aggression, response_time, clutch, comms, games,
                   embedding <-> :embedding AS distance
            FROM players
            WHERE LOWER(archetype) IN ({role_placeholders})
            ORDER BY distance ASC
            LIMIT 20
        """)
        candidates = conn.execute(query, {
            "embedding": str(embedding),
            **role_params
        }).fetchall()

    if not candidates:
        return {"error": "No candidates found"}

    # Stage 2: Linear Regression ranking
    results = []
    for c in candidates:
        c = dict(c._mapping)
        pair = archetype + "_" + c["archetype"].lower()
        pair_encoded = le.transform([pair])[0]
        avg_aggression = (aggression + c["aggression"]) / 2
        avg_response_time = (response_time + c["response_time"]) / 2
        avg_clutch = (clutch + c["clutch"]) / 2
        avg_comms = (comms + c["comms"]) / 2
        avg_games = (games + c["games"]) / 2

        features = np.array([[pair_encoded, avg_aggression, avg_response_time, avg_clutch, avg_comms, avg_games]])
        win_prob = float(np.clip(model.predict(features)[0], 0, 1))

        results.append({
            "username": c["username"],
            "archetype": c["archetype"],
            "win_probability": round(win_prob, 4),
            "vector_distance": round(c["distance"], 4)
        })

    results.sort(key=lambda x: x["win_probability"], reverse=True)
    return results[:top_k]