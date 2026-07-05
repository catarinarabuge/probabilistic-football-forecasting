from pgmpy.estimators import MaximumLikelihoodEstimator, BayesianEstimator


def train_mle(model, df):
    """
    Learn CPTs using Maximum Likelihood Estimation.
    """
    model.fit(df, estimator=MaximumLikelihoodEstimator)
    return model


def train_bayes(model, df, equivalent_sample_size: int = 10):
    """
    Learn CPTs using Bayesian Estimation with a BDeu prior.
    """
    model.fit(
        df,
        estimator=BayesianEstimator,
        prior_type="BDeu",
        equivalent_sample_size=equivalent_sample_size,
    )
    return model