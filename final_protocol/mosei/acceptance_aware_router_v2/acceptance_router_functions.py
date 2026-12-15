
import numpy as np

METHODS = [
    "semantic_text",
    "semantic_multimodal",
    "semantic_retrieval"
]


def adaptive_router_features(
    outputs,
    method,
    estimated_prompt_cost
):

    p = np.asarray(
        outputs["p"],
        dtype=np.float64
    )

    n, k = p.shape

    centers = (
        np.arange(k)
        - (k - 1) / 2
    )

    entropy = -np.sum(
        p * np.log(
            np.clip(p, 1e-12, 1)
        ),
        axis=1
    )

    sorted_p = np.sort(
        p, axis=1
    )

    margin = (
        sorted_p[:, -1]
        - sorted_p[:, -2]
    )

    expected = p @ centers

    variance = np.maximum(
        p @ (centers ** 2)
        - expected ** 2,
        0
    )

    onehot = np.zeros((n, 3))

    onehot[
        :, METHODS.index(method)
    ] = 1

    X = np.column_stack([

        p,

        entropy,

        margin,

        p.max(axis=1),

        expected,

        variance,

        onehot,

        np.asarray(outputs["a"]),

        np.asarray(outputs["Q"]),

        np.asarray(outputs["U"]),

        np.asarray(
            outputs["D"]
        ).reshape(n, -1),

        np.asarray(
            outputs["text_ok"]
        ).reshape(-1),

        np.asarray(
            outputs["observed_frames"]
        ),

        np.asarray(
            outputs["original_frames"]
        ),

        np.log1p(
            np.asarray(
                estimated_prompt_cost
            ).reshape(-1)
        )

    ]).astype(np.float32)

    assert np.isfinite(X).all()

    return X


def predict_acceptance_router(
    package,
    X
):

    classifier = package[
        "acceptance_model"
    ]

    probabilities = (
        classifier.predict_proba(X)
    )

    classes = classifier.classes_

    if 1 in classes:

        acceptance = probabilities[
            :, np.flatnonzero(
                classes == 1
            )[0]
        ]

    else:

        acceptance = np.zeros(len(X))

    gains = package[
        "benefit_harm_model"
    ].predict(X)

    benefit = np.maximum(
        gains[:, 0], 0
    )

    harm = np.maximum(
        gains[:, 1], 0
    )

    net_gain = (
        benefit
        - package["harm_penalty"] * harm
    )

    return (
        acceptance,
        benefit,
        harm,
        net_gain
    )


def select_unique_budget(
    scores,
    costs,
    budget,
    eligible,
    sample_ids
):

    scores = np.asarray(scores)
    costs = np.asarray(costs)
    eligible = np.asarray(
        eligible, dtype=bool
    )
    sample_ids = np.asarray(
        sample_ids
    ).astype(str)

    selected = np.zeros(
        len(scores),
        dtype=bool
    )

    remaining = int(budget)

    used_ids = set()

    candidates = np.flatnonzero(
        eligible
        & np.isfinite(scores)
        & (scores > 0)
        & (costs > 0)
    )

    # Deterministic ordering for tied scores.
    order = candidates[
        np.lexsort((
            candidates,
            costs[candidates],
            -scores[candidates]
        ))
    ]

    for i in order:

        sid = sample_ids[i]

        if sid in used_ids:
            continue

        if costs[i] > remaining:
            continue

        selected[i] = True

        remaining -= int(
            costs[i]
        )

        used_ids.add(sid)

    assert costs[selected].sum() <= budget

    assert len(
        set(sample_ids[selected])
    ) == selected.sum()

    return selected
