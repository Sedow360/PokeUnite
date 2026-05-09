import os
import sys
import pickle
import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from db import engine

def load_data():
    with engine.connect() as conn:
        result = conn.execute(text("SELECT * FROM synergy_outcomes"))
        df = pd.DataFrame(result.fetchall(), columns=result.keys())
    return df

def train():
    df = load_data()

    df["pair"] = df["archetype_1"] + "_" + df["archetype_2"]
    le = LabelEncoder()
    df["pair_encoded"] = le.fit_transform(df["pair"])

    features = ["pair_encoded", "avg_aggression", "avg_response_time", "avg_clutch", "avg_comms", "avg_games"]
    X = df[features].values
    y = df["win"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    print(model.coef_, model.intercept_)

    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    print(f"Test MSE: {mse:.4f}")

    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    le_path = os.path.join(os.path.dirname(__file__), "label_encoder.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(le_path, "wb") as f:
        pickle.dump(le, f)

    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train()