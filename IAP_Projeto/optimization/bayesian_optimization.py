from skopt import BayesSearchCV
from sklearn.linear_model import LogisticRegression


def optimize_lr(X, y, n_iter: int = 15, cv: int = 3, random_state: int = 42):
    """
    Bayesian Optimization for Logistic Regression hyperparameter C.
    """
    opt = BayesSearchCV(
        estimator=LogisticRegression(max_iter=1000),
        search_spaces={
            "C": (1e-3, 10.0, "log-uniform"),
        },
        n_iter=n_iter,
        cv=cv,
        scoring="neg_log_loss",
        random_state=random_state,
    )

    opt.fit(X, y)

    return opt.best_estimator_, opt.best_params_, opt.best_score_