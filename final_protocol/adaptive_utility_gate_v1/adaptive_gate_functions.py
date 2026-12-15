import numpy as np

def adaptive_gate_features(
    o,
    p_llm,
    relevance,
    method,
    cost
):

    p = np.asarray(
        o["p"],
        dtype=np.float64
    )

    pL = np.asarray(
        p_llm,
        dtype=np.float64
    )

    n, k = p.shape

    assert p.shape == pL.shape
    assert k == 7

    centers = np.arange(
        -3, 4, dtype=float
    )

    eps = 1e-12

    # Base and LLM uncertainty
    base_entropy = -np.sum(
        p * np.log(
            np.clip(p, eps, 1)
        ),
        axis=1
    )

    llm_entropy = -np.sum(
        pL * np.log(
            np.clip(pL, eps, 1)
        ),
        axis=1
    )

    base_expected = p @ centers
    llm_expected = pL @ centers

    # Probability disagreement
    absolute_difference = np.abs(
        p - pL
    )

    distribution_agreement = np.sum(
        p * pL,
        axis=1
    )

    base_cdf = np.cumsum(
        p, axis=1
    )[:, :-1]

    llm_cdf = np.cumsum(
        pL, axis=1
    )[:, :-1]

    ordinal_disagreement = np.mean(
        (base_cdf - llm_cdf) ** 2,
        axis=1
    )

    # Confidence margins
    base_sorted = np.sort(
        p, axis=1
    )

    llm_sorted = np.sort(
        pL, axis=1
    )

    base_margin = (
        base_sorted[:, -1]
        - base_sorted[:, -2]
    )

    llm_margin = (
        llm_sorted[:, -1]
        - llm_sorted[:, -2]
    )

    # Prompt-method indicators
    methods = [
        "semantic_text",
        "semantic_multimodal",
        "semantic_retrieval"
    ]

    method_code = np.zeros(
        (n, len(methods))
    )

    method_code[
        :, methods.index(method)
    ] = 1

    # Observable modality reliability features
    observable = []

    for key in [
        "a", "Q", "U", "D", "text_ok"
    ]:

        values = np.asarray(
            o[key],
            dtype=np.float64
        ).reshape(n, -1)

        observable.append(values)

    # Retrieval relevance
    relevance = np.asarray(
        relevance,
        dtype=np.float64
    ).reshape(n, -1)

    cost = np.asarray(
        cost,
        dtype=np.float64
    ).reshape(n)

    # No labels, sample IDs, or source group
    # identities are included as features.

    features = np.column_stack([

        p,
        pL,

        absolute_difference,

        base_entropy,
        llm_entropy,

        base_expected,
        llm_expected,

        np.abs(
            base_expected - llm_expected
        ),

        p.max(axis=1),
        pL.max(axis=1),

        base_margin,
        llm_margin,

        distribution_agreement,

        ordinal_disagreement,

        np.log1p(cost),

        relevance,

        method_code,

        *observable

    ])

    assert features.shape[0] == n

    assert np.isfinite(features).all()

    return features


def choose_adaptive_actions(
    predicted_gain,
    valid
):

    predicted_gain = np.asarray(
        predicted_gain,
        dtype=float
    )

    valid = np.asarray(
        valid,
        dtype=bool
    )

    n = len(valid)

    assert predicted_gain.shape == (n, 3)

    # Base preservation always has zero utility.
    utility = np.column_stack([

        np.zeros(n),

        predicted_gain

    ])

    utility[
        ~np.isfinite(utility)
    ] = -np.inf

    actions = utility.argmax(axis=1)

    best_utility = utility[
        np.arange(n),
        actions
    ]

    actions[
        ~valid | (best_utility <= 0)
    ] = 0

    return actions
