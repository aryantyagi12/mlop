import pandas as pd
import joblib
import json
import os

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


def train_model():

    df = pd.read_csv("data/processed/houses.csv")

    X = df[["area", "bedrooms", "age"]]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = LinearRegression()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    r2 = r2_score(y_test, predictions)

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        model,
        "models/house_price.joblib"
    )

    metrics = {
        "rmse": float(rmse),
        "r2_score": float(r2)
    }

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("Model training completed")
    print(metrics)


if __name__ == "__main__":
    train_model()