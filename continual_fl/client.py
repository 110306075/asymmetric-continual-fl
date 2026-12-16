"""Dual-path local optimization on the same minibatches.

The caller supplies the segmentation loss and local data loader. Model objects
are reused by the coordinator; Adam optimizers are recreated per client round.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from .personalization import (apply_private, cpu_state, sync_parameter_aliases,
                              surrogate_scores)

def unpack_batch(batch, device):
    """Common MONAI dictionary and (image, label) batch conventions."""
    if isinstance(batch, dict):
        def find(names):
            for k in names:
                if k in batch:
                    return batch[k]
            return None
        x = find(("image", "img", "ct", "x"))
        y = find(("label", "mask", "seg", "segmentation", "y"))
    elif isinstance(batch, (list, tuple)) and len(batch) >= 2:
        x, y = batch[:2]
    else:
        raise TypeError(f"Unexpected loader batch type: {type(batch)!r}")
    if x is None or y is None:
        raise KeyError("Expected image/label in a MONAI batch; adjust unpack_batch")
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def logits_of(output):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise TypeError("Model returned an unsupported output. Adjust logits_of().")


def iter_steps(loader, count):
    """Exactly count batches, even when a finite DataLoader is shorter."""
    if count < 1:
        raise ValueError("n_iters must be >=1. Never silently train one iteration")
    it = iter(loader)
    for _ in range(count):
        try:
            yield next(it)
        except StopIteration:
            it = iter(loader)
            try:
                yield next(it)
            except StopIteration as e:
                raise RuntimeError("Empty client training loader") from e


def _grad_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _grad_norm_and_optionally_clip(model, max_grad_norm):
    """Norm of *unscaled* gradients; optionally clip to bound rare extreme steps.

    With max_grad_norm=0 there is NO clipping, preserving the original FedAvg
    optimizer policy. The norm is used to detect AMP overflows before the
    personalization surrogate ever reads potentially infinite gradients.
    """
    params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not params:
        raise RuntimeError("Model path had no gradients")
    threshold = float(max_grad_norm) if max_grad_norm > 0 else float('inf')
    norm = torch.nn.utils.clip_grad_norm_(
        params, max_norm=threshold, error_if_nonfinite=False)
    return float(norm.item())


def train_client(loader, global_state, private, groups, aliases, alpha, device,
                  lr, n_iters, alpha_lr, alpha_reg, alpha_mode, grad_norm,
                  max_alpha_step, g_model, p_model, scaler,
                  *, loss_fn, amp, weight_decay, max_amp_retries=12, max_grad_norm=0.0):
    """Perform exactly n_iters *successful* updates to BOTH model pathways.

    AMP may produce Inf/NaN unscaled gradients despite a finite forward loss.
    IMPORTANT: detect this before computing the alpha surrogate, and retry the
    SAME batch after scaler.update() reduces the loss scale. Never step only
    one of the two optimizers, and never update alpha for a failed attempt.
    Persistent nonfinite grads stop with context; they are not silently masked.
    """
    device = torch.device(device)
    alpha = dict(alpha)
    use_amp = bool(amp and device.type == 'cuda')
    g_model.load_state_dict(global_state, strict=True)
    p_model.load_state_dict(apply_private(global_state, private, groups, aliases), strict=True)
    g_model.train()
    p_model.train()
    private_keys = {k for members in groups.values() for k in members}
    for key, p in p_model.named_parameters():
        p.requires_grad_(key in private_keys)
    g_opt = torch.optim.Adam([p for p in g_model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    p_opt = torch.optim.Adam([p for p in p_model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    losses_g, losses_p = [], []
    alpha_scores = {m: [] for m in groups}
    successful_steps, overflow_retries = 0, 0
    last_grad_norms = {'global': 0.0, 'personal': 0.0}
    min_amp_scale = float(scaler.get_scale())

    for batch_index, batch in enumerate(iter_steps(loader, n_iters), start=1):
        x, y = unpack_batch(batch, device)
        for attempt in range(1, max_amp_retries + 2):
            g_opt.zero_grad(set_to_none=True)
            p_opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                lg = loss_fn(logits_of(g_model(x)), y)
            if not bool(torch.isfinite(lg)):
                raise FloatingPointError(
                    f'Nonfinite GLOBAL forward loss at batch {batch_index}, attempt {attempt}; '
                    'this is not fixed by lowering AMP gradient scale.')
            scaler.scale(lg).backward()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                lp = loss_fn(logits_of(p_model(x)), y)
            if not bool(torch.isfinite(lp)):
                raise FloatingPointError(
                    f'Nonfinite PRIVATE forward loss at batch {batch_index}, attempt {attempt}; '
                    'this is not fixed by lowering AMP gradient scale.')
            scaler.scale(lp).backward()
            # GradScaler's unscale_ both divides the grads and records found_inf.
            scaler.unscale_(g_opt)
            scaler.unscale_(p_opt)
            norm_g = _grad_norm_and_optionally_clip(g_model, max_grad_norm)
            norm_p = _grad_norm_and_optionally_clip(p_model, max_grad_norm)
            last_grad_norms = {'global': norm_g, 'personal': norm_p}
            if not (math.isfinite(norm_g) and math.isfinite(norm_p)):
                old_scale = float(scaler.get_scale())
                # No optimizer.step for either model and no alpha update.
                # Calling update without scaler.step is valid: unscale_ has
                # already registered the nonfinite gradient(s).
                scaler.update()
                new_scale = float(scaler.get_scale())
                min_amp_scale = min(min_amp_scale, new_scale)
                overflow_retries += 1
                if (not scaler.is_enabled() or new_scale >= old_scale or
                        attempt > max_amp_retries):
                    raise FloatingPointError(
                        f'Persistent nonfinite gradients at batch {batch_index} '
                        f'after {attempt} attempts; global_norm={norm_g}, '
                        f'private_norm={norm_p}, AMP_scale={old_scale}->{new_scale}. '
                        'Try investigating numerical stability / FP32 training; '
                        'do not silently skip this minibatch.')
                continue
            # All gradients of BOTH models are now finite and unscaled.
            if alpha_mode == 'learned':
                scores = surrogate_scores(g_model, p_model, groups, alpha, grad_norm)
                for m, score in scores.items():
                    step = alpha_lr * (score + alpha_reg * alpha[m])
                    step = max(-max_alpha_step, min(max_alpha_step, step))
                    alpha[m] = max(0.0, min(1.0, alpha[m] - step))
                    alpha_scores[m].append(score)
            scaler.step(g_opt)
            scaler.step(p_opt)
            scaler.update()
            min_amp_scale = min(min_amp_scale, float(scaler.get_scale()))
            successful_steps += 1
            losses_g.append(float(lg.detach().item()))
            losses_p.append(float(lp.detach().item()))
            break
        else:
            raise RuntimeError('AMP retry loop exhausted unexpectedly')

    if successful_steps != n_iters:
        raise RuntimeError(f'Expected {n_iters} completed dual optimizer steps, '
                           f'got {successful_steps}')
    global_post = sync_parameter_aliases(cpu_state(g_model), aliases)
    personal_post = sync_parameter_aliases(cpu_state(p_model), aliases)
    for name, state in (('global', global_post), ('private', personal_post)):
        for k, t in state.items():
            if t.is_floating_point() and not bool(torch.isfinite(t).all()):
                raise FloatingPointError(f'Nonfinite {name} weight {k} after local training')
    trained_private = {k: personal_post[k].clone() for keys in groups.values() for k in keys}
    score_means = {m: float(np.mean(vals)) if vals else 0.0 for m, vals in alpha_scores.items()}
    diagnostics = {'amp_overflow_retries': overflow_retries,
                   'min_amp_scale': min_amp_scale,
                   'final_amp_scale': float(scaler.get_scale()),
                   'last_grad_norms': last_grad_norms}
    return (global_post, trained_private, alpha, float(np.mean(losses_g)),
            float(np.mean(losses_p)), score_means, successful_steps, diagnostics)


def train_global_client(loader, global_state, aliases, device, lr, n_iters,
                        model, scaler, *, loss_fn, amp, weight_decay,
                        max_amp_retries=12, max_grad_norm=0.0):
    """Global-only local optimization after personalization is declined.

    Uses the same optimizer, minibatch budget and AMP retry policy as the
    global pathway of the asymmetric trainer. No private model is accessed.
    """
    device = torch.device(device)
    use_amp = bool(amp and device.type == 'cuda')
    model.load_state_dict(global_state, strict=True)
    model.train()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=weight_decay)
    losses = []
    for batch in iter_steps(loader, n_iters):
        x, y = unpack_batch(batch, device)
        for attempt in range(max_amp_retries + 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = loss_fn(logits_of(model(x)), y)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite global forward loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = _grad_norm_and_optionally_clip(model, max_grad_norm)
            if not math.isfinite(norm):
                old_scale = float(scaler.get_scale())
                scaler.update()
                if (not scaler.is_enabled() or float(scaler.get_scale()) >= old_scale
                        or attempt == max_amp_retries):
                    raise FloatingPointError('Persistent nonfinite global gradients')
                continue
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().item()))
            break
    state = sync_parameter_aliases(cpu_state(model), aliases)
    if any(v.is_floating_point() and not bool(torch.isfinite(v).all())
           for v in state.values()):
        raise FloatingPointError('Nonfinite global state after local training')
    return state, float(np.mean(losses)), len(losses)
