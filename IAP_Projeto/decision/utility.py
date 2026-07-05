import numpy as np
import pandas as pd


OUTCOMES = ["H", "D", "A"]


def odds_to_prob(h, d, a, normalize: bool = True):
    """
    Convert decimal odds into implied probabilities.

    If normalize=True, remove bookmaker overround by normalizing probabilities.
    """
    probs = np.array([1 / h, 1 / d, 1 / a], dtype=float)

    if normalize:
        probs = probs / probs.sum()

    return probs


def expected_value(p_model, odds):
    """
    Expected value for a unit stake:
        EV = p_model * odds - 1
    """
    return p_model * odds - 1


def build_utility_table(df, model, X):
    """
    Build a complete utility table comparing:
    - model probabilities
    - market implied probabilities
    - expected value for H/D/A
    - disagreement between model and market
    """
    utility_df = df.copy()
    probs = model.predict_proba(X)
    classes = list(model.classes_)

    for idx, cls in enumerate(classes):
        utility_df[f"model_prob_{cls}"] = probs[:, idx]

    for outcome in OUTCOMES:
        if f"model_prob_{outcome}" not in utility_df.columns:
            utility_df[f"model_prob_{outcome}"] = np.nan

    utility_df["market_prob_H_raw"] = 1 / utility_df["h_odds"]
    utility_df["market_prob_D_raw"] = 1 / utility_df["d_odds"]
    utility_df["market_prob_A_raw"] = 1 / utility_df["a_odds"]

    market_sum = (
        utility_df["market_prob_H_raw"]
        + utility_df["market_prob_D_raw"]
        + utility_df["market_prob_A_raw"]
    )

    utility_df["market_prob_H"] = utility_df["market_prob_H_raw"] / market_sum
    utility_df["market_prob_D"] = utility_df["market_prob_D_raw"] / market_sum
    utility_df["market_prob_A"] = utility_df["market_prob_A_raw"] / market_sum

    utility_df["EV_H"] = utility_df["model_prob_H"] * utility_df["h_odds"] - 1
    utility_df["EV_D"] = utility_df["model_prob_D"] * utility_df["d_odds"] - 1
    utility_df["EV_A"] = utility_df["model_prob_A"] * utility_df["a_odds"] - 1

    utility_df["best_ev"] = utility_df[["EV_H", "EV_D", "EV_A"]].max(axis=1)
    utility_df["best_ev_action"] = (
        utility_df[["EV_H", "EV_D", "EV_A"]]
        .idxmax(axis=1)
        .str.replace("EV_", "")
    )
    utility_df["positive_ev"] = utility_df["best_ev"] > 0

    for outcome in OUTCOMES:
        utility_df[f"diff_{outcome}"] = (
            utility_df[f"model_prob_{outcome}"]
            - utility_df[f"market_prob_{outcome}"]
        )

    utility_df["max_abs_disagreement"] = (
        utility_df[["diff_H", "diff_D", "diff_A"]]
        .abs()
        .max(axis=1)
    )

    return utility_df


def market_favorite(row):
    """
    Return the outcome with the lowest odds.
    """
    odds = {
        "H": row["h_odds"],
        "D": row["d_odds"],
        "A": row["a_odds"],
    }
    return min(odds, key=odds.get)


def policy_model_or_market(df, model_decisions):
    """
    Decision policy:
    - if the model accepts, use model prediction
    - if the model rejects, defer to market favorite
    """
    policy_predictions = []

    for i, decision in enumerate(model_decisions):
        if decision == "REJECT":
            policy_predictions.append(market_favorite(df.iloc[i]))
        else:
            policy_predictions.append(decision)

    return policy_predictions


def top_disagreements(utility_df, n: int = 10):
    """
    Return games where model probabilities disagree most with market probabilities.
    """
    cols = [
        "date", "ht", "at", "result",
        "h_odds", "d_odds", "a_odds",
        "model_prob_H", "model_prob_D", "model_prob_A",
        "market_prob_H", "market_prob_D", "market_prob_A",
        "diff_H", "diff_D", "diff_A",
        "best_ev_action", "best_ev",
        "max_abs_disagreement",
    ]

    available_cols = [c for c in cols if c in utility_df.columns]

    return (
        utility_df
        .sort_values("max_abs_disagreement", ascending=False)
        [available_cols]
        .head(n)
    )