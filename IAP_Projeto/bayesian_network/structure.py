from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import HillClimbSearch


def build_manual_structure():
    """
    Knowledge Engineering Bayesian Network.

    The structure reflects plausible domain assumptions:
    - team form and attacking profile influence both market expectations and result;
    - odds_favorite is a market-based proxy that also informs the result.
    """
    model = DiscreteBayesianNetwork([
        ("ht_form", "odds_favorite"),
        ("at_form", "odds_favorite"),
        ("joint_attack", "odds_favorite"),
        ("h2h_dominance", "odds_favorite"),

        ("ht_form", "result"),
        ("at_form", "result"),
        ("joint_attack", "result"),
        ("h2h_dominance", "result"),
        ("odds_favorite", "result"),
    ])

    return model


def learn_structure_hill_climb(df):
    """
    Automatic structure learning using Hill Climbing.

    Uses BIC when available. Different pgmpy versions expose scoring functions
    differently, so the implementation is intentionally robust.
    """
    hc = HillClimbSearch(df)

    try:
        from pgmpy.estimators import BIC
        learned_dag = hc.estimate(scoring_method=BIC(df))
    except Exception:
        try:
            from pgmpy.estimators import BicScore
            learned_dag = hc.estimate(scoring_method=BicScore(df))
        except Exception:
            learned_dag = hc.estimate(scoring_method="bic-d")

    model = DiscreteBayesianNetwork(learned_dag.edges())
    return model


def build_structure():
    """
    Backwards-compatible alias.
    """
    return build_manual_structure()