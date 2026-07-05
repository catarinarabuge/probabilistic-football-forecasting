import numpy as np
from sklearn.metrics import accuracy_score, log_loss


def multiclass_brier_score(y_true, probs, classes):
    """
    Multiclass Brier Score.

    For each observation:
        sum_k (p_k - y_k)^2

    Then averaged over all observations.
    """
    y_true = np.array(y_true)
    classes = list(classes)

    class_to_idx = {cls: i for i, cls in enumerate(classes)}
    y_onehot = np.zeros_like(probs)

    for i, label in enumerate(y_true):
        y_onehot[i, class_to_idx[label]] = 1

    return np.mean(np.sum((probs - y_onehot) ** 2, axis=1))


def evaluate(model, X, y):
    """
    Evaluate a probabilistic classifier.
    """
    preds = model.predict(X)
    probs = model.predict_proba(X)
    classes = list(model.classes_)

    return {
        "accuracy": accuracy_score(y, preds),
        "log_loss": log_loss(y, probs, labels=classes),
        "brier_score_multiclass": multiclass_brier_score(y, probs, classes),
    }


def evaluate_predictions(y_true, y_pred):
    """
    Accuracy for already-computed predictions.
    """
    return accuracy_score(y_true, y_pred)