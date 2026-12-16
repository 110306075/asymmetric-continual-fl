"""In-process federated round coordination and newcomer adaptation."""
from dataclasses import dataclass
import math
import torch
from .adaptation import assess_personalization
from .aggregation import fedavg
from .client import train_client, train_global_client, _grad_scaler
from .personalization import (cpu_state, state_copy, parameter_aliases,
                              sync_parameter_aliases, apply_private,
                              mix_private_after_aggregation, resolve_groups)


@dataclass
class ClientState:
    private: dict
    alpha: dict
    mode: str
    assessment_ready: bool = False


class Coordinator:
    """Coordinate global updates and optional asymmetric personalization.

    Supply separate models of the same architecture. Start from a fresh or
    existing global model; register clients to initialize their private state
    from it. The caller owns data preparation, validation, and training settings.
    """
    def __init__(self, global_model, personal_model, *, device, amp=False,
                 shallow_regex=None, head_regex=None):
        if global_model is personal_model:
            raise ValueError('The two model pathways must be separate instances')
        self.device = torch.device(device)
        self.amp = bool(amp and self.device.type == 'cuda')
        self.global_model = global_model.to(self.device)
        self.personal_model = personal_model.to(self.device)
        self.aliases = parameter_aliases(self.global_model)
        self.groups = resolve_groups(self.global_model, shallow_regex, head_regex)
        if parameter_aliases(self.personal_model) != self.aliases:
            raise ValueError('Model parameter names and aliases must match')
        self.global_state = sync_parameter_aliases(cpu_state(self.global_model), self.aliases)
        self.personal_model.load_state_dict(self.global_state, strict=True)
        self.clients = {}
        self.scaler = _grad_scaler(self.amp)
        self.round = 0

    def register_client(self, client_id, *, alpha_init, assess_on_arrival=False):
        """Initialize a client from the current global model.

        Established clients use asymmetric personalization. Set
        assess_on_arrival=True for a newcomer that needs one assessment round
        before selecting its continuation policy.
        """
        if client_id in self.clients:
            raise ValueError('Client is already registered')
        if not 0 <= alpha_init <= 1:
            raise ValueError('alpha_init must be in [0, 1]')
        self.clients[client_id] = ClientState(
            {k: self.global_state[k].clone() for keys in self.groups.values() for k in keys},
            {group: float(alpha_init) for group in self.groups},
            'assessment' if assess_on_arrival else 'personal')

    def predictor_state(self, client_id, predictor=None):
        """Return selected predictor, or explicitly request a validation candidate."""
        state = self.clients[client_id]
        if predictor is None:
            if state.mode == 'assessment':
                raise ValueError('Select a policy first or request an explicit candidate')
            predictor = state.mode
        if predictor == 'global':
            return state_copy(self.global_state)
        if predictor == 'personal':
            if state.mode == 'global':
                raise ValueError('Personalization is disabled for this client')
            return apply_private(self.global_state, state.private,
                                 self.groups, self.aliases)
        raise ValueError('predictor must be global or personal')

    def select_personalization(self, client_id, global_dice, personal_dice, *,
                               min_improvement, confidence):
        """Commit a newcomer's policy using paired held-out validation scores.

        The caller evaluates both candidate states after the assessment round.
        A global decision discards private parameters and mixing coefficients;
        subsequent rounds train only the global pathway for that client.
        """
        state = self.clients[client_id]
        if state.mode != 'assessment' or not state.assessment_ready:
            raise ValueError('Selection requires a completed newcomer assessment round')
        decision = assess_personalization(global_dice, personal_dice,
                                          min_improvement=min_improvement,
                                          confidence=confidence)
        state.mode = decision.predictor
        state.assessment_ready = False
        if state.mode == 'global':
            state.private.clear()
            state.alpha.clear()
        return decision

    def run_round(self, loaders, counts, *, loss_fn, lr, n_iters, weight_decay,
                  alpha_lr, alpha_reg, alpha_mode, grad_norm, max_alpha_step,
                  max_amp_retries=12, max_grad_norm=0.0):
        """Train active pathways, aggregate global updates, mix private weights.

        All registered clients contribute global updates. Assessment and
        personal modes use the asymmetric dual-path trainer; global mode uses
        only the global trainer. Complete pending selection before another round.
        """
        ids = list(self.clients)
        if not ids or set(loaders) != set(ids) or set(counts) != set(ids):
            raise ValueError('Loaders and counts must match registered clients')
        if any(not math.isfinite(float(counts[c])) or counts[c] <= 0 for c in ids):
            raise ValueError('Client sample counts must be finite and positive')
        if any(s.assessment_ready for s in self.clients.values()):
            raise ValueError('Select newcomer policies before continuing training')
        if alpha_mode not in ('fixed', 'learned') or grad_norm not in ('none', 'numel'):
            raise ValueError('Invalid coefficient update settings')
        if not all(math.isfinite(v) and v >= 0 for v in
                   (lr, weight_decay, alpha_lr, alpha_reg, max_grad_norm)) or n_iters < 1 or not math.isfinite(max_alpha_step) or max_alpha_step <= 0 or max_amp_retries < 0:
            raise ValueError('Invalid training settings')
        updates, private_updates, diagnostics = {}, {}, {}
        for c in ids:
            state = self.clients[c]
            if state.mode == 'global':
                update, loss, steps = train_global_client(
                    loaders[c], self.global_state, self.aliases, self.device,
                    lr, n_iters, self.global_model, self.scaler, loss_fn=loss_fn,
                    amp=self.amp, weight_decay=weight_decay,
                    max_amp_retries=max_amp_retries, max_grad_norm=max_grad_norm)
                updates[c] = update
                diagnostics[c] = {'global_loss': loss, 'personal_loss': None,
                                  'steps': steps, 'alpha': {}, 'mode': state.mode}
                continue
            update, private, alpha, lg, lp, _, steps, _ = train_client(
                loaders[c], self.global_state, state.private, self.groups,
                self.aliases, state.alpha, self.device, lr, n_iters,
                alpha_lr, alpha_reg, alpha_mode, grad_norm, max_alpha_step,
                self.global_model, self.personal_model, self.scaler,
                loss_fn=loss_fn, amp=self.amp, weight_decay=weight_decay,
                max_amp_retries=max_amp_retries, max_grad_norm=max_grad_norm)
            updates[c] = update
            private_updates[c] = (private, alpha)
            diagnostics[c] = {'global_loss': lg, 'personal_loss': lp,
                              'steps': steps, 'alpha': dict(alpha), 'mode': state.mode}
        aggregate = fedavg([updates[c] for c in ids], [counts[c] for c in ids],
                           list(self.global_state))
        aggregate = sync_parameter_aliases(aggregate, self.aliases)
        if any(v.is_floating_point() and not bool(torch.isfinite(v).all()) for v in aggregate.values()):
            raise FloatingPointError('Nonfinite aggregated state')
        for c, (private, alpha) in private_updates.items():
            state = self.clients[c]
            state.private = mix_private_after_aggregation(
                aggregate, private, self.groups, alpha)
            state.alpha = alpha
            state.assessment_ready = state.mode == 'assessment'
        self.global_state = aggregate
        self.round += 1
        return diagnostics
