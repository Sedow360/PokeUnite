from fastapi import FastAPI
from pydantic import BaseModel
from data.engine import get_recommendations

app = FastAPI()

class PlayerRequest(BaseModel):
    archetype: str
    aggression: float
    response_time: float
    clutch: float
    comms: float
    games: int
    top_k: int

@app.post("/recommend")
def recommend(player: PlayerRequest):
    return get_recommendations(
        player.archetype, player.aggression, player.response_time,
        player.clutch, player.comms, player.games, player.top_k
    )