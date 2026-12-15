
import numpy as np

def adaptive_gate_features(
    outputs,
    p_llm,
    relevance,
    method,
    cost
):

    p = np.asarray(
        outputs["p"],
        dtype=np.float64
    )

    q = np.asarray(
        p_llm,
        dtype=np.float64
    )

    n, k = p.shape

    assert q.shape == p.shape

    centers = np.arange(k) - (k - 1) / 2

    def entropy(x):

        safe = np.clip(
            x, 1e-12, 1.0
        )

        return -np.sum(
            safe * np.log(safe),
            axis=1
        )

    def margin(x):

        s = np.sort(
            x,
            axis=1
        )

        return s[:, -1] - s[:, -2]

    mean_p = p @ centers
    mean_q = q @ centers

    method_names = [
        "semantic_text",
        "semantic_multimodal",
        "semantic_retrieval"
    ]

    assert method in method_names

    method_onehot = np.zeros(
        (n, 3),
        dtype=np.float64
    )

    method_onehot[
        :, method_names.index(method)
    ] = 1.0

    cdf_disagreement = np.mean(
        np.abs(
            np.cumsum(p, axis=1)[:, :-1]
            -
            np.cumsum(q, axis=1)[:, :-1]
        ),
        axis=1
    )

    X = np.column_stack([

        p,

        q,

        np.abs(p - q),

        entropy(p),

        entropy(q),

        mean_p,

        mean_q,

        np.abs(mean_p - mean_q),

        p.max(axis=1),

        q.max(axis=1),

        margin(p),

        margin(q),

        np.sum(p * q, axis=1),

        cdf_disagreement,

        np.log1p(
            np.asarray(cost).reshape(-1)
        ),

        np.asarray(relevance).reshape(-1),

        method_onehot,

        np.asarray(
            outputs["a"],
            dtype=np.float64
        ),

        np.asarray(
            outputs["Q"],
            dtype=np.float64
        ),

        np.asarray(
            outputs["U"],
            dtype=np.float64
        ),

        np.asarray(
            outputs["D"],
            dtype=np.float64
        ).reshape(n, -1),

        np.asarray(
            outputs["text_ok"],
            dtype=np.float64
        ).reshape(-1)

    ]).astype(np.float32)

    assert np.isfinite(X).all()

    return X


def choose_adaptive_actions(
    predicted_gain,
    valid
):

    predicted_gain = np.asarray(
        predicted_gain
    )

    valid = np.asarray(
        valid,
        dtype=bool
    )

    all_gains = np.column_stack([
        np.zeros(len(valid)),
        predicted_gain
    ])

    actions = np.argmax(
        all_gains,
        axis=1
    )

    actions[~valid] = 0

    return actions.astype(np.int64)


def apply_adaptive_gate(
    gate_model,
    X,
    valid
):

    valid = np.asarray(
        valid,
        dtype=bool
    )

    predicted_gains = np.zeros(
        (len(X), 3),
        dtype=np.float64
    )

    if valid.any():

        predicted_gains[valid] = (
            gate_model.predict(X[valid])
        )

    actions = choose_adaptive_actions(
        predicted_gains,
        valid
    )

    return actions, predicted_gains
