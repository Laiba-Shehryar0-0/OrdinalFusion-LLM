def build_semantic_evidence_prompt(
    payload,
    use_multimodal=False,
    use_retrieval=False
):

    prompt = (
        "Classify the emotional sentiment expressed by the query.\n"
        "Choose exactly one class index:\n"
        + CLASS_TEXT
    )

    if use_retrieval:

        references = payload.get("training_examples", [])

        prompt += (
            "\n\nRelated labeled training examples "
            "(these are references only and are not "
            "observations of the query):\n"
        )

        for j, reference in enumerate(references):

            sentiment = float(
                reference["training_sentiment"]
            )

            ordinal_class = int(
                of.ordinal(
                    np.array([sentiment]),
                    DATASET_NAME
                )[0]
            )

            prompt += (
                f"Example {j+1}: "
                + json.dumps(
                    reference["transcript"],
                    ensure_ascii=False
                )
                + f"\nSentiment class: {ordinal_class}; "
                + f"similarity: {reference['similarity']}\n"
            )

    if use_multimodal:

        summaries = payload.get(
            "observed_classifier_summaries", []
        )

        prompt += (
            "\n\nAvailable modality classifier estimates "
            "(not ground truth):\n"
            + "\n".join(str(s) for s in summaries)
            + "\nUse these estimates cautiously. "
            "Do not assume missing cues."
        )

    prompt += (
        "\n\nTranscript: "
        + json.dumps(
            payload["query_transcript"],
            ensure_ascii=False
        )
        + "\nAnswer with only the class index "
        "from 0 to 6, not the sentiment intensity."
        "\nAnswer:"
    )

    return prompt
