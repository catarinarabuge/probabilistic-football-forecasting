import numpy as np
from sklearn.base import clone
from sklearn.model_selection import train_test_split


def conformal_nb(model, X, y, alpha: float = 0.1, random_state: int = 42):
    """
    Split conformal prediction for multiclass classification.

    Non-conformity score:
        s(x, y) = 1 - P_model(y | x)
    """
    X_train, X_cal, y_train, y_cal = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    cal_model = clone(model)
    cal_model.fit(X_train, y_train)

    probs = cal_model.predict_proba(X_cal)
    classes = list(cal_model.classes_)
    class_to_idx = {cls: i for i, cls in enumerate(classes)}

    y_cal_array = np.array(y_cal)

    scores = np.array([
        1 - probs[i, class_to_idx[y_cal_array[i]]]
        for i in range(len(y_cal_array))
    ])

    q = np.quantile(scores, 1 - alpha)

    return cal_model, q


def predict_set(model, X, q):
    """
    Return prediction sets as lists of class labels.
    """
    probs = model.predict_proba(X)
    classes = np.array(model.classes_)

    prediction_sets = []

    for p in probs:
        included = classes[(1 - p) <= q]
        prediction_sets.append(list(included))

    return prediction_sets


def conformal_coverage(prediction_sets, y_true):
    """
    Empirical coverage of conformal prediction sets.
    """
    y_array = np.array(y_true)

    return np.mean([
        y_array[i] in prediction_sets[i]
        for i in range(len(y_array))
    ])


def average_set_size(prediction_sets):
    """
    Average size of conformal prediction sets.
    """
    return np.mean([len(s) for s in prediction_sets])