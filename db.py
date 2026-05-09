from dotenv import load_dotenv
import os
from sqlalchemy import create_engine, text

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

engine = create_engine(DATABASE_URL)

def init_db():
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS players (
                id SERIAL PRIMARY KEY,
                username TEXT NOT NULL,
                archetype TEXT NOT NULL,
                aggression FLOAT NOT NULL,
                response_time FLOAT NOT NULL,
                clutch FLOAT NOT NULL,
                comms FLOAT NOT NULL,
                games INTEGER DEFAULT 0,
                embedding vector(5)
            )
        """))

        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS synergy_outcomes (
                id SERIAL PRIMARY KEY,
                archetype_1 TEXT NOT NULL,
                archetype_2 TEXT NOT NULL,
                avg_aggression FLOAT NOT NULL,
                avg_response_time FLOAT NOT NULL,
                avg_clutch FLOAT NOT NULL,
                avg_comms FLOAT NOT NULL,
                avg_games INTEGER DEFAULT 0,
                win FLOAT NOT NULL
            )
        """))

        conn.commit()
    print("DB initialized.")

if __name__ == "__main__":
    init_db()