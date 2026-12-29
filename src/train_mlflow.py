
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. Connect to MLflow
def train_with_mlflow(tracking_uri="http://127.0.0.1:5000"):
    """Train RandomForest experiments, log to MLflow, and promote the best model."""
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()

    # 2. Set experiment
    mlflow.set_experiment("house-price-prediction")

    # 3. Load dataset
    df = pd.read_csv("data/raw/house_price_training_data.csv")

    # 4. Separate features and target
    X = df[["area", "bedrooms", "bathrooms", "age"]]
    y = df["price"]

    # 5. Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # 6. Experiment configurations
    experiments = [
        {"n_estimators": 100, "max_depth": 10},
        {"n_estimators": 200, "max_depth": 10},
        {"n_estimators": 300, "max_depth": 15}
    ]

    best_rmse = float("inf")
    best_model_version = None

    # 7. Train models
    for config in experiments:

        with mlflow.start_run():

            model = RandomForestRegressor(
                n_estimators=config["n_estimators"],
                max_depth=config["max_depth"],
                random_state=42
            )

            model.fit(X_train, y_train)

            # Predictions
            predictions = model.predict(X_test)

            # Evaluation
            rmse = mean_squared_error(
                y_test,
                predictions
            ) ** 0.5

            r2 = r2_score(y_test, predictions)

            # Log parameters and metrics
            mlflow.log_params(config)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2_score", r2)

            # Register model
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="house_price_model",
                registered_model_name="house-price-model",
                input_example=X_train.head(5),
                skops_trusted_types=["sklearn.tree._tree.Tree"]
            )

            version = model_info.registered_model_version

            print("Configuration:", config)
            print("RMSE:", rmse)
            print("R2 Score:", r2)
            print("Model Version:", version)
            print("-" * 40)

            # Select best model based on RMSE
            if rmse < best_rmse:
                best_rmse = rmse
                best_model_version = version

    # 8. Assign champion alias
    if best_model_version is not None:

        client.set_registered_model_alias(
            name="house-price-model",
            alias="champion",
            version=str(best_model_version)
        )

        print("Best Model Version:", best_model_version)
        print("Best RMSE:", best_rmse)
        print("Champion alias updated successfully!")


if __name__ == "__main__":
    train_with_mlflow()
