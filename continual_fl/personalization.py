"""Parameter groups, alias-safe state assembly and adaptive mixing."""
from __future__ import annotations
import math
import re
import torch

def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_copy(state):
    return {k: v.clone() for k, v in state.items()}


def parameter_aliases(model):
    """All state_dict names for each *identical* torch Parameter.

    MONAI DynUNet's `skip_layers` recursively references the exact same modules as
    `input_block` / `downsamples` / `upsamples`. state_dict() serializes BOTH paths,
    while named_parameters() de-duplicates by default. Loading unsynchronized aliases
    can silently overwrite a personalized parameter with the older global copy.
    """
    aliases = {}
    canonical_for_id = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        canonical = canonical_for_id.setdefault(id(p), name)
        aliases.setdefault(canonical, []).append(name)
    state = model.state_dict()
    for canonical, names in aliases.items():
        for name in names:
            if name not in state:
                raise RuntimeError(f"Missing parameter alias from state_dict: {name}")
    return aliases


def sync_parameter_aliases(state, aliases):
    """Canonical parameter value wins; copies every alias in the serialized dict."""
    for canonical, names in aliases.items():
        if canonical not in state:
            raise KeyError(canonical)
        for name in names:
            if name != canonical:
                state[name] = state[canonical].clone()
    return state


def apply_private(global_state, private, groups, aliases):
    """Construct an alias-consistent full state for private evaluation/training."""
    expected = {k for names in groups.values() for k in names}
    if set(private) != expected:
        raise ValueError(f"Expected {len(expected)} canonical private parameters; got {len(private)}")
    state = state_copy(global_state)
    for canonical, value in private.items():
        state[canonical] = value.clone()
        for alias in aliases[canonical]:
            state[alias] = value.clone()
    return sync_parameter_aliases(state, aliases)


def resolve_groups(model, shallow_regex=None, head_regex=None):
    """Identify actual MONAI DynUNet blocks; never silently omit requested blocks.

    DynUNet's upsamples are ordered deepest -> shallowest, so the final decoder is
    the largest `upsamples.N` (not upsamples.0). The model may be wrapped, e.g.
    `backbone.upsamples.3`.
    """
    named = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if (shallow_regex is None) != (head_regex is None):
        raise ValueError('Supply both group patterns, or neither for auto detection')
    if shallow_regex is None:
        up_ids = sorted({int(m.group(1)) for name in named
                         for m in [re.search(r'(?:^|\.)upsamples\.(\d+)\.', name)] if m})
        if not up_ids or up_ids != list(range(max(up_ids) + 1)):
            raise ValueError('Cannot verify DynUNet upsampling blocks; supply explicit group patterns')
        last = up_ids[-1]
        shallow_regex = r'(?:^|\.)(?:input_block|downsamples\.0)\.'
        head_regex = rf'(?:^|\.)(?:upsamples\.{last}|output_block)\.'
        must_have = {'input_block': False, 'downsamples.0': False,
                     f'upsamples.{last}': False, 'output_block': False}
        for key in named:
            for block in must_have:
                if re.search(r'(?:^|\.)' + re.escape(block) + r'\.', key):
                    must_have[block] = True
        if not all(must_have.values()):
            raise ValueError(f'DynUNet block detection incomplete: {must_have}')
    groups = {}
    for group, regex in (('S', shallow_regex), ('H', head_regex)):
        pat = re.compile(regex)
        keys = sorted(k for k in named if pat.search(k))
        if not keys:
            raise ValueError(f'No trainable parameters match {group} regex {regex!r}. '
                             'Inspect model.named_parameters() for the correct prefixes.')
        groups[group] = keys
    overlap = set(groups['S']) & set(groups['H'])
    if overlap:
        raise ValueError(f'Overlapping personalization groups: {sorted(overlap)[:10]}')
    if len(set(named) - set(groups['S']) - set(groups['H'])) == 0:
        raise ValueError('No global-only trainable core remains')
    return groups


def surrogate_scores(g_model, p_model, groups, alpha, grad_norm):
    """Use unscaled gradients for MAPFL-inspired directional derivative.

    'none' is the raw parameter-space inner product. 'numel' is an optional
    controlled ablation; it changes the meaning and magnitude of this score.
    """
    gn, pn = dict(g_model.named_parameters()), dict(p_model.named_parameters())
    result = {}
    with torch.no_grad():
        for group, keys in groups.items():
            a = alpha[group]
            score = None
            count = 0
            for key in keys:
                g, p = gn[key], pn[key]
                if g.grad is None or p.grad is None:
                    raise RuntimeError(f'Missing gradient in {group} for {key}')
                # Double precision only for this small scalar reduction. Prevents
                # finite float32 gradients from overflowing in the sum/product.
                delta = (p.detach() - g.detach()).double()
                direction = ((1-a)*g.grad.detach().double() +
                             a*p.grad.detach().double())
                val = torch.sum(delta * direction)
                score = val if score is None else score + val
                count += g.numel()
            # One GPU-to-CPU synchronization per group, not one per parameter.
            result[group] = float((score / count if grad_norm == 'numel' else score).item())
            if not math.isfinite(result[group]):
                raise FloatingPointError(f'Nonfinite alpha controller gradient for {group} '
                                         'despite finite gradient norms')
    return result


def mix_private_after_aggregation(aggregated_global, personalized_local,
                                  groups, alpha):
    """Round-end interpolation against the *aggregated* global checkpoint.

    This ensures alpha=0 is exactly the global model. Mixing with the client's
    pre-aggregation global model would make alpha=0 still client-specific.
    """
    new_private = {}
    for m, keys in groups.items():
        a = alpha[m]
        for k in keys:
            new_private[k] = (a * personalized_local[k] +
                              (1-a) * aggregated_global[k]).clone()
    return new_private
