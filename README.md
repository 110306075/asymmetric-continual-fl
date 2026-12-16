# Asymmetric Continual Learning for Federated Liver Segmentation and Volumetry under Dynamic Client Participation

Selected research implementation of asymmetric personalized federated learning for cross-institutional liver segmentation. The method addresses institutional data heterogeneity through selective local personalization and confidence-guided adaptation to newly participating clients.

## Framework

```mermaid
flowchart TD
    A[Global model] --> B[Global local optimization]
    A --> C{Personalization active or under assessment?}
    C -->|Yes| D[Selective local optimization]
    P[Persistent private parameters] --> D
    B --> E[Sample-weighted global aggregation]
    B --> F[Adaptive coefficient update]
    D --> F
    D --> G[Private parameter integration]
    F --> G
    E --> G
    E --> A
    G --> P
    C -->|No| H[Global pathway only]
```

The global pathway optimizes all trainable parameters. The personalized pathway optimizes only the early encoder and final decoder/head groups on the same local minibatches, retaining the global core. A MAPFL-inspired gradient surrogate updates group-specific mixing coefficients. Only global-path updates are aggregated; private parameters are interpolated with the newly aggregated global state.

### New client adaptation

```mermaid
flowchart TD
    A[New client joins] --> B[Initialize from current global model]
    B --> C[Initial dual-path assessment round]
    C --> D[Paired held-out validation Dice scores]
    D --> E{Mean gain above threshold AND LCB above zero?}
    E -->|Yes| F[Continue asymmetric personalized FL]
    E -->|No| G[Continue global-only FL]
```

The mean paired Dice gain must strictly exceed a predefined minimum improvement, and its one-sided Student-t lower confidence bound must be strictly positive. Both conditions are required. The caller supplies the threshold, confidence level and paired validation scores. A rejected client still contributes global updates, but its personalized pathway is disabled. An accepted client retains both optimization pathways required by asymmetric personalization.

## Code structure

| Module | Purpose |
| --- | --- |
| `coordinator.py` | Federated rounds, registration and continuation policy |
| `client.py` | Dual-path and global-only local optimization |
| `aggregation.py` | Sample-weighted global aggregation |
| `personalization.py` | Parameter selection, adaptive mixing and state integration |
| `adaptation.py` | Paired Dice and lower confidence bound assessment |

The caller provides the model, loss, loaders and training arguments. The group resolver supports MONAI DynUNet parameter naming or explicit regular expressions. Register a newcomer with `assess_on_arrival=True`, perform a federated round, evaluate the two states returned by `predictor_state(client_id, 'global')` and `predictor_state(client_id, 'personal')` on the same held-out cases, and call `select_personalization` with the paired scores before continuing. The selected predictor can then be retrieved with `predictor_state(client_id)`.

## Basic checks

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Scope

This repository presents selected components of the author's contribution to a coauthored research project. It is an in-process FL implementation rather than a network deployment or full paper reproduction. The dual-path training mechanism is extracted from the final research trainer. The confidence-guided continuation policy is implemented here as the intended final workflow; the original comparative experiments continued both pathways to collect results. Synthetic checks verify core operations, not clinical segmentation performance or full experimental equivalence. No pilot package, institutional data, trained models or detailed experimental configurations are included.
