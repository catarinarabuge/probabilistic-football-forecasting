from pgmpy.inference import VariableElimination


def query_home_good_favorite(model):
    """
    Probability of match result when home team has good form and is favorite.
    """
    infer = VariableElimination(model)

    return infer.query(
        variables=["result"],
        evidence={
            "ht_form": "good",
            "odds_favorite": "home",
        },
    )


def query_average_forms(model):
    """
    Probability of result when both teams have average form.
    """
    infer = VariableElimination(model)

    return infer.query(
        variables=["result"],
        evidence={
            "ht_form": "average",
            "at_form": "average",
        },
    )


def query_h2h_dominance(model, dominance="home_dominant"):
    """
    Probability of result given head-to-head dominance.
    """
    infer = VariableElimination(model)

    return infer.query(
        variables=["result"],
        evidence={
            "h2h_dominance": dominance,
        },
    )


def query_joint_attack(model, joint_attack="strong x weak"):
    """
    Probability of result given joint attacking profile.
    """
    infer = VariableElimination(model)

    return infer.query(
        variables=["result"],
        evidence={
            "joint_attack": joint_attack,
        },
    )


def run_query(model):
    """
    Default query kept for compatibility.
    """
    return query_home_good_favorite(model)