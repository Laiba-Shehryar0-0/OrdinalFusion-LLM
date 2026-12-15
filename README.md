# OrdinalFusion-LLM

## Research Title

OrdinalFusion-LLM: Budget-Aware LLM-Augmented Multimodal
Fusion for Robust Fine-Grained Sentiment Analysis at Scale

## Overview

OrdinalFusion-LLM integrates reliability-aware ordinal
multimodal prediction, frozen language-model reasoning,
adaptive integration and acceptance-aware budget routing.

## Framework Components

- Reliability-aware multimodal fusion
- Masked temporal representation learning
- Fine-grained ordinal sentiment prediction
- Ranked probability score-based supervision
- Frozen Qwen2.5-1.5B-Instruct reasoning
- Retrieval-augmented semantic evidence
- Adaptive utility integration gate
- Acceptance-aware budget-constrained routing

## Datasets

- CMU-MOSI
- CMU-MOSEI
- CH-SIMS

CH-SIMS uses a custom source-video-disjoint split.

## Independent Evaluation

| Dataset | Held-out segments | Source groups |
|---|---:|---:|
| CMU-MOSI | 686 | 31 |
| CMU-MOSEI | 4659 | 676 |
| CH-SIMS | 472 | 12 |
| Total | 5817 | 719 |

## Experimental Budget

Budget fractions: 0%, 10%, 25%, 50%, 75%, and 100%.

Primary evaluation: 25% nominal token-budget cap.

## Research Findings

Under clean observations, the proposed method reduces
RPS relative to base-only prediction by:

- CMU-MOSI: 0.701%
- CMU-MOSEI: 1.020%
- CH-SIMS: 0.016%

Compared with utility-only routing, the combined
selected LLM token-cost proxy decreases by 66.19%.

These results establish a dataset-dependent trade-off,
not universal predictive superiority.

## Source Code Organization

- code/: Frozen neural framework implementation
- final_protocol/adaptive_utility_gate_v1/: Adaptive gate
- final_protocol/acceptance_aware_router_v2/: Budget router
- final_protocol/mosei/: MOSEI-specific implementations
- final_protocol/sims/: CH-SIMS-specific implementation
- final_protocol/recovered_semantic_prompt_builder.py:
  Semantic prompt construction

## Framework Version

v1.6-L1.1

## Framework SHA-256

c1a8c2e7001475bd9c9631c11dec460777198f027ba9f2010b1945a1d2b82f34

## Frozen Language Model

Qwen/Qwen2.5-1.5B-Instruct

Revision:
989aa7980e4cf806f80c7fef2b1adb7bc71aa306

## Reproducibility

This repository provides the available Python implementations.

Complete experimental reproduction additionally requires
execution notebooks, dependency versions, dataset access,
partition assignments, configurations and trained artifacts.

Raw datasets, pretrained model weights and private
credentials are not distributed in this repository.

## License

To be finalized by the authors.
