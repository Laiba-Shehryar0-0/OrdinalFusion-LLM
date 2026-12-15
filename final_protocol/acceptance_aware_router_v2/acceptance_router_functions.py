import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def fit_probability(X, y, kind):

    y = np.asarray(y, dtype=int)

    if len(y) == 0:
        return {"constant": 0.0}

    if len(np.unique(y)) == 1:
        return {"constant": float(y.mean())}

    if kind == "logistic":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1,
                max_iter=1000,
                random_state=42
            )
        )

    elif kind == "extra_trees":
        model = ExtraTreesClassifier(
            n_estimators=200,
            max_depth=4,
            min_samples_leaf=12,
            random_state=42,
            n_jobs=-1
        )

    else:
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=4,
            min_samples_leaf=12,
            random_state=42,
            n_jobs=-1
        )

    model.fit(X, y)
    return {"model": model}


def predict_probability(artifact, X):

    if "constant" in artifact:
        return np.full(len(X), artifact["constant"])

    return artifact["model"].predict_proba(X)[:, 1]


def fit_magnitude(X, y):

    y = np.asarray(y, dtype=float)

    if len(y) < 30:
        return {
            "constant": float(y.mean()) if len(y) else 0.0
        }

    model = ExtraTreesRegressor(
        n_estimators=150,
        max_depth=3,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    return {"model": model}


def predict_magnitude(artifact, X):

    if "constant" in artifact:
        return np.full(len(X), artifact["constant"])

    return np.maximum(0, artifact["model"].predict(X))


def fit_acceptance_router(X, Y, A, kind):

    positive = Y > 1e-12
    negative = Y < -1e-12

    return {
        "acceptance": fit_probability(X, A, kind),

        "positive": fit_probability(
            X[A], positive[A], kind
        ),

        "negative": fit_probability(
            X[A], negative[A], kind
        ),

        "positive_magnitude": fit_magnitude(
            X[positive], Y[positive]
        ),

        "negative_magnitude": fit_magnitude(
            X[negative], -Y[negative]
        )
    }


def predict_acceptance_router(model, X):

    pa = predict_probability(model["acceptance"], X)
    pp = predict_probability(model["positive"], X)
    pn = predict_probability(model["negative"], X)

    # Ensure conditional benefit and harm probabilities
    # cannot sum to more than one.
    normalizer = np.maximum(1.0, pp + pn)

    pp = pp / normalizer
    pn = pn / normalizer

    mp = predict_magnitude(model["positive_magnitude"], X)
    mn = predict_magnitude(model["negative_magnitude"], X)

    benefit = pa * pp * mp
    harm = pa * pn * mn

    return {
        "acceptance": pa,
        "benefit": benefit,
        "harm": harm,
        "net_gain": benefit - harm
    }
