from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import LabelEncoder


def encode_features(X):
    """
    Encode categorical input features into integer categories required by CategoricalNB.
    """
    X_encoded = X.copy()
    encoders = {}

    for col in X_encoded.columns:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
        encoders[col] = le

    return X_encoded, encoders


def train_nb(X, y, alpha: float = 1.0):
    """
    Train a Categorical Naive Bayes classifier.

    y is intentionally kept with the original labels (A, D, H).
    """
    X_encoded, encoders = encode_features(X)

    model = CategoricalNB(alpha=alpha)
    model.fit(X_encoded, y)

    return model, X_encoded, y, encoders