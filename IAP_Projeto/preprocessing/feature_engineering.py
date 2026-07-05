import pandas as pd


DISCRETE_FEATURES = [
    "ht_form",
    "at_form",
    "joint_attack",
    "h2h_dominance",
    "odds_favorite",
]

TARGET = "result"


def select_features(df: pd.DataFrame):
    """
    Select the categorical/discretized variables used by the probabilistic models.

    The dataset already includes engineered and discretized variables.
    Therefore, this function does not create new features; it only selects
    the relevant predictors and target variable.
    """
    X = df[DISCRETE_FEATURES].copy()
    y = df[TARGET].copy()
    return X, y


def describe_dataset(df: pd.DataFrame):
    """
    Print a compact overview of the dataset.
    """
    print("Shape:", df.shape)
    print("\nColumns:")
    print(list(df.columns))

    print("\nTarget distribution:")
    print(df[TARGET].value_counts())

    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False).head(10))


def get_bn_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return only the variables used in the Bayesian Network.
    All columns are converted to categorical strings for pgmpy compatibility.
    """
    cols = DISCRETE_FEATURES + [TARGET]
    bn_df = df[cols].copy()

    for col in bn_df.columns:
        bn_df[col] = bn_df[col].astype(str).astype("category")

    return bn_df