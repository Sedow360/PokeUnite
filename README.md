# Pokemon Unite Matchmaking Engine

A two-stage ML matchmaking system that recommends teammates based on playstyle compatibility and predicted win probability.

## Architecture

**Stage 1 — Semantic Retrieval**
Player stats (aggression, response time, clutch, comms, games) are stored as 5D vectors in PostgreSQL via pgvector. Given a querying player, the engine filters candidates by role affinity and retrieves the top 20 closest matches using vector similarity search.

**Stage 2 — ML Ranking**
A Linear Regression model (trained on synthetic match history) predicts a win probability for each candidate pairing. Results are sorted by predicted win probability and returned.

## Stack
- **FastAPI** — inference endpoint
- **PostgreSQL + pgvector** — vector similarity retrieval (Supabase)
- **Scikit-Learn** — Linear Regression ranking model

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Add a `.env` file in the root:
```
DATABASE_URL="postgresql://...
```

Then run in order:
```bash
python db.py                  # initialize tables
python data/gen_data.py  # seed synthetic data
python data/train.py          # train and save model
uvicorn main:app --reload     # start API
```

## Usage

`POST /recommend`

```json
{
  "archetype": "attacker",
  "aggression": 0.5,
  "response_time": 0.5,
  "clutch": 0.9,
  "comms": 0.9,
  "games": 800,
  "top_k": 20
}
```

Returns a list of players sorted by `win_probability`.
Something like this:
```json
[
  {
    "username": "player_103",
    "archetype": "All-Rounder",
    "win_probability": 0.8802,
    "vector_distance": 128.0012
  },
  {
    "username": "player_122",
    "archetype": "All-Rounder",
    "win_probability": 0.8622,
    "vector_distance": 326.0013
  },
  ...,
  {
    "username": "player_131",
    "archetype": "Speedster",
    "win_probability": 0.7954,
    "vector_distance": 358.002
  },
  {
    "username": "player_186",
    "archetype": "Speedster",
    "win_probability": 0.7202,
    "vector_distance": 83.007
  }
]
```