import pandas as pd
import os

def prepare_data():

    os.makedirs("data/processed", exist_ok=True)

    df = pd.read_csv("data/raw/houses.csv")

    # Remove missing values
    df = df.dropna()

    # Save processed data
    df.to_csv(
        "data/processed/houses.csv",
        index=False
    )

    print("Data preprocessing completed")


if __name__ == "__main__":
    prepare_data()