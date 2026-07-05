import pandas as pd


def load_data(path: str = "data/dataset.csv") -> pd.DataFrame:
    """
    Load the final processed dataset provided for the project.
    """
    df = pd.read_csv(path)
    return df