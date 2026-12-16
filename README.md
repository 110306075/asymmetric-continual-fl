# Asymmetric Continual Federated Learning

Research implementation for cross-institutional liver segmentation and volumetry under dynamic client participation. The framework addresses institutional data heterogeneity through selective local adaptation while maintaining a shared global model.

## Framework

- **Asymmetric learning:** the global pathway optimizes all trainable parameters, while the local pathway updates only the shallow encoder and final decoder/head.
- **Adaptive integration:** only global-path updates are aggregated. Group-specific mixing coefficients combine local parameters with the updated global model.
- **Dynamic client adaptation:** a new client starts from the current global model and undergoes an initial assessment round. Selective local adaptation continues only when both validation conditions are satisfied:

  $$\overline{\Delta\mathrm{Dice}} > \tau \quad \land \quad \mathrm{LCB}_{1-\alpha}(\Delta\mathrm{Dice}) > 0$$

  Here, the Dice improvement is paired across the same held-out validation cases, $\tau$ is a predefined threshold, and LCB is the one-sided Student-t lower confidence bound.

## Implementation

| Module (`continual_fl/`) | Responsibility |
| --- | --- |
| `coordinator.py` | Federated rounds and dynamic client participation |
| `client.py` | Dual-path and global-only optimization |
| `aggregation.py` | Sample-weighted global aggregation |
| `personalization.py` | Parameter selection, adaptive mixing and integration |
| `adaptation.py` | Confidence-guided continuation decision |

Models, loss functions, data loaders and training settings are supplied by the caller.

## Scope

This repository presents selected components of the author's contribution to a coauthored research project. It is an in-process implementation, not a network deployment or complete experimental reproduction. The continuation policy reflects the intended framework; the original comparative experiments retained both pathways for evaluation. Institutional data, trained weights and detailed experimental configurations are excluded.
