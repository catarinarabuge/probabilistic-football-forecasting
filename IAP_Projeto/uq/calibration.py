import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve


def reliability_diagram(model, X, y, n_bins: int = 10):
    """
    One-vs-rest reliability diagram for each class.
    """
    probs = model.predict_proba(X)
    classes = list(model.classes_)

    plt.figure(figsize=(7, 6))

    for i, cls in enumerate(classes):
        y_bin = (y == cls).astype(int)
        prob_true, prob_pred = calibration_curve(
            y_bin,
            probs[:, i],
            n_bins=n_bins,
            strategy="uniform",
        )
        plt.plot(prob_pred, prob_true, marker="o", label=f"Class {cls}")

    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed frequency")
    plt.title("Reliability Diagram — One-vs-Rest Calibration")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.show()