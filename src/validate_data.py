
import pandas as pd


def validate_dataset(file_path):

    df = pd.read_csv(file_path)

    required_columns = [
        "area",
        "bedrooms",
        "bathrooms",
        "age",
        "price"
    ]

    # Check required columns
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Check missing values
    if df[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values")

    # Check numeric types
    for column in required_columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(
                f"{column} must contain numeric values"
            )

    # Check positive values
    if (df[["area", "bedrooms", "bathrooms", "price"]] <= 0).any().any():
        raise ValueError("Invalid non-positive values detected")

    # Age cannot be negative
    if (df["age"] < 0).any():
        raise ValueError("Age cannot be negative")

    print("Dataset validation successful")


if __name__ == "__main__":
    validate_dataset("data/raw/house_price_training_data.csv")
