import numpy as np


def reject(model, X, threshold: float = 0.6):
    """
    Reject option based on maximum predicted probability.

    If the model confidence is below the threshold, the model abstains.
    Otherwise, it returns the predicted class label.
    """
    probs = model.predict_proba(X)
    classes = np.array(model.classes_)

    decisions = []

    for p in probs:
        confidence = np.max(p)
        pred_class = classes[np.argmax(p)]

        if confidence < threshold:
            decisions.append("REJECT")
        else:
            decisions.append(pred_class)

    return decisions


def reject_summary(decisions, y_true=None):
    """
    Summarize reject option results.
    """
    decisions = np.array(decisions)
    reject_rate = np.mean(decisions == "REJECT")
    accept_rate = 1 - reject_rate

    summary = {
        "reject_rate": reject_rate,
        "accept_rate": accept_rate,
        "n_rejected": int(np.sum(decisions == "REJECT")),
        "n_accepted": int(np.sum(decisions != "REJECT")),
    }

    if y_true is not None:
        y_array = np.array(y_true)
        accepted_idx = np.where(decisions != "REJECT")[0]

        if len(accepted_idx) > 0:
            accepted_accuracy = np.mean(decisions[accepted_idx] == y_array[accepted_idx])
        else:
            accepted_accuracy = np.nan

        summary["accepted_accuracy"] = accepted_accuracy

    return summary