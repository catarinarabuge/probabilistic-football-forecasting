from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def train_lr(X, y, test_size: float = 0.2, random_state: int = 42):
    """
    Train a Logistic Regression model for multiclass classification.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
    )

    model.fit(X_train, y_train)

    return model, X_test, y_test