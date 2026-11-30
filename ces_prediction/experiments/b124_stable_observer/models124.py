"""Positive causal neural observer with an exact scalar left-ZOH transition.

This is a registered response/observation hypothesis, not a calibrated local
thermal law.  M and tau depend on the observed prefix, never on the integrated
U.  Conditional on that prefix, each transition contracts its incoming U by
exp(-dt/tau); this is not a contraction claim for the complete neural mapping.
The exposure arm averages a future 10 ms trajectory with forcing frozen at the
decision time.  It reads no future measurements and is not a verified CES
spectral observation operator.  All three arms have identical parameters.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KINDS = ('direct', 'stable_instant', 'stable_exposure')
WIDTH, HIDDEN, BLOCK = 39, 64, 32
TAU_MIN, TAU_SPAN, EXPOSURE_SECONDS = .01, .99, .01


class Model(nn.Module):
    def __init__(self, kind, ti_mu_eV, ti_sd_eV):
        super().__init__()
        if kind not in KINDS:
            raise ValueError('Unknown B124 kind: ' + str(kind))
        if not (np.isfinite(ti_mu_eV) and ti_mu_eV > 0
                and np.isfinite(ti_sd_eV) and ti_sd_eV > 0):
            raise ValueError('Positive finite TRAIN-only Ti mean/SD required')
        self.kind = kind
        self.register_buffer('ti_mu_eV', torch.tensor(float(ti_mu_eV), dtype=torch.float32))
        self.register_buffer('ti_sd_eV', torch.tensor(float(ti_sd_eV), dtype=torch.float32))
        self.recurrent = nn.GRU(WIDTH, HIDDEN, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, HIDDEN),
                                     nn.GELU(approximate='none'), nn.Linear(HIDDEN, 3))
        nn.init.zeros_(self.readout[3].weight)
        nn.init.zeros_(self.readout[3].bias)
        with torch.no_grad():
            fraction = (.1 - TAU_MIN) / TAU_SPAN
            self.readout[3].bias[1] = math.log(fraction / (1. - fraction))

    @staticmethod
    def _check_x(x):
        if x.ndim != 3 or x.shape[-1] != WIDTH or x.shape[1] < 1:
            raise ValueError('Expected nonempty [batch, time, 39]')

    def _parameters_from_hidden(self, x, h):
        has = x[..., 18] > .5
        anchor = torch.where(has, x[..., 16] * self.ti_sd_eV + self.ti_mu_eV,
                             self.ti_mu_eV) / 1000.
        if not bool(torch.all(torch.isfinite(anchor) & (anchor > 0))):
            raise ValueError('Nonpositive or nonfinite visible CES anchor')
        dt = torch.expm1(x[..., 15])
        if not bool(torch.all(torch.isfinite(dt) & (dt >= 0))):
            raise ValueError('Nonfinite or negative interval duration')
        base = anchor + torch.log(-torch.expm1(-anchor))
        g = self.readout(h)
        mean = F.softplus(base + g[..., 0])
        tau = TAU_MIN + TAU_SPAN * torch.sigmoid(g[..., 1])
        initial = F.softplus(base + g[..., 2])
        return mean, tau, initial, dt

    @staticmethod
    def _integrate(mean, tau, initial, dt):
        """Exact linear recurrence in blocks, preserving the entire graph.

        For one block, U_i = exp(L_i) U_in + sum_{j<=i}
        exp(L_i-L_j) b_j, L_i=sum_{k<=i} log(a_k).
        No division by tiny prefix products, truncation or state detach occurs.
        Right-padded rows have dt=0, hence a=1 and b=0.
        """
        values = [initial[:, :1]]
        incoming = initial[:, :1]
        for start in range(1, mean.shape[1], BLOCK):
            end = min(start + BLOCK, mean.shape[1])
            loga = -dt[:, start:end] / tau[:, start-1:end-1]
            prefix = torch.cumsum(loga, dim=1)
            size = end - start
            mask = torch.ones((size, size), dtype=torch.bool, device=mean.device).tril()
            difference = prefix[:, :, None] - prefix[:, None, :]
            # Upper-triangle differences can be very positive.  Mask BEFORE
            # exp, not afterwards, to avoid inf*0 and nonfinite gradients.
            safe = torch.where(mask[None, ...], difference, torch.zeros_like(difference))
            kernel = torch.exp(safe) * mask.to(mean.dtype)[None, ...]
            forcing = -torch.expm1(loga) * mean[:, start-1:end-1]
            block = torch.exp(prefix) * incoming + torch.bmm(kernel, forcing[..., None]).squeeze(-1)
            values.append(block)
            incoming = block[:, -1:]
        return torch.cat(values, dim=1)

    def _select_output(self, mean, tau, state):
        if self.kind == 'direct':
            return mean
        if self.kind == 'stable_instant':
            return state
        weight = -torch.expm1(-EXPOSURE_SECONDS / tau) * tau / EXPOSURE_SECONDS
        return mean + (state - mean) * weight

    def forward_components(self, x):
        """Return dict of [batch,time] prediction, M, tau and U with explicit units.

        M/U/prediction are in keV; tau is in seconds.  U is a model state, not
        an independently identified latent true temperature.
        """
        self._check_x(x)
        hidden, _ = self.recurrent(x)
        mean, tau, initial, dt = self._parameters_from_hidden(x, hidden)
        state = self._integrate(mean, tau, initial, dt)
        return {'prediction': self._select_output(mean, tau, state),
                'M': mean, 'tau': tau, 'U': state}

    def forward(self, x, lengths=None):
        """Return [batch,time] keV; caller masks right padding in the loss."""
        self._check_x(x)
        hidden, _ = self.recurrent(x)
        mean, tau, initial, dt = self._parameters_from_hidden(x, hidden)
        if self.kind == 'direct':
            return mean
        state = self._integrate(mean, tau, initial, dt)
        return self._select_output(mean, tau, state)

    def forward_step(self, x, state=None):
        """Return [batch] keV and (GRU state, U, M, tau), without detaching.

        The GRU state is [1,batch,64]; the three physical-model scalars are
        [batch].  Pass state=None only at an actual segment start.  The first
        row uses its learned positive initialization regardless of its dt.
        """
        if x.ndim == 2:
            x = x[:, None, :]
        self._check_x(x)
        if x.shape[1] != 1:
            raise ValueError('forward_step requires exactly one time row')
        if state is not None and len(state) != 4:
            raise ValueError('Expected (GRU state, U, M, tau)')
        hidden, recurrent_state = self.recurrent(x, None if state is None else state[0])
        mean, tau, initial, dt = self._parameters_from_hidden(x, hidden)
        mean, tau, initial, dt = (v[:, 0] for v in (mean, tau, initial, dt))
        if state is None:
            current = initial
        else:
            loga = -dt / state[3]
            current = torch.exp(loga) * state[1] - torch.expm1(loga) * state[2]
        prediction = self._select_output(mean, tau, current)
        return prediction, (recurrent_state, current, mean, tau)


def numpy_forward(weights, x, kind, ti_mu_eV=None, ti_sd_eV=None,
                  state=None, return_state=False, return_components=False):
    """Independent float64 scalar-loop GRU and observer replay (no torch ops).

    Input can be [time,39] or [batch,time,39], including right padding.  The
    optional continuation state has the forward_step tuple convention.  With
    return_components=True the main result is a dict matching the torch API;
    with return_state=True return (main result, final continuation state).
    """
    from scipy.special import erf
    if kind not in KINDS:
        raise ValueError('Unknown B124 kind: ' + str(kind))
    a = np.asarray(x, dtype=np.float64)
    single = a.ndim == 2
    if single:
        a = a[None, ...]
    if a.ndim != 3 or a.shape[-1] != WIDTH or a.shape[1] < 1:
        raise ValueError('Expected nonempty [time,39] or [batch,time,39]')
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite sequence input')
    w = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
    mu = float(w['ti_mu_eV']) if ti_mu_eV is None else float(ti_mu_eV)
    sd = float(w['ti_sd_eV']) if ti_sd_eV is None else float(ti_sd_eV)
    if not (np.isfinite(mu) and mu > 0 and np.isfinite(sd) and sd > 0):
        raise ValueError('Positive finite TRAIN-only Ti mean/SD required')
    batch, length, _ = a.shape
    hidden = np.zeros((batch, HIDDEN), dtype=np.float64)
    old_u = old_m = old_tau = None
    if state is not None:
        if len(state) != 4:
            raise ValueError('Expected (GRU state, U, M, tau)')
        rec = np.asarray(state[0], dtype=np.float64)
        if rec.shape != (1, batch, HIDDEN) or not np.isfinite(rec).all():
            raise ValueError('Invalid recurrent continuation state')
        hidden = rec[0].copy()
        old_u, old_m, old_tau = (np.asarray(v, dtype=np.float64).copy() for v in state[1:])
        if any(v.shape != (batch,) or not np.isfinite(v).all() or not (v > 0).all()
               for v in (old_u, old_m, old_tau)):
            raise ValueError('Invalid positive scalar continuation state')
    result = {k: np.empty((batch, length), dtype=np.float64) for k in ('prediction', 'M', 'tau', 'U')}

    def sigmoid(v):
        return np.exp(-np.logaddexp(0., -v))

    def softplus(v):
        return np.where(v > 20., v, np.logaddexp(0., v))

    for t in range(length):
        row = a[:, t]
        inp = row @ w['recurrent.weight_ih_l0'].T + w['recurrent.bias_ih_l0']
        rec = hidden @ w['recurrent.weight_hh_l0'].T + w['recurrent.bias_hh_l0']
        ir, iz, inn = np.split(inp, 3, axis=-1)
        hr, hz, hn = np.split(rec, 3, axis=-1)
        reset, update = sigmoid(ir + hr), sigmoid(iz + hz)
        candidate = np.tanh(inn + reset * hn)
        hidden = (1. - update) * candidate + update * hidden
        centered = hidden - hidden.mean(axis=-1, keepdims=True)
        normalized = centered / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + 1e-5)
        normalized = normalized * w['readout.0.weight'] + w['readout.0.bias']
        activation = normalized @ w['readout.1.weight'].T + w['readout.1.bias']
        activation = .5 * activation * (1. + erf(activation / np.sqrt(2.)))
        g = activation @ w['readout.3.weight'].T + w['readout.3.bias']
        anchor = np.where(row[:, 18] > .5, row[:, 16] * sd + mu, mu) / 1000.
        dt = np.expm1(row[:, 15])
        if not (np.isfinite(anchor).all() and (anchor > 0).all()
                and np.isfinite(dt).all() and (dt >= 0).all()):
            raise ValueError('Invalid visible anchor or interval duration')
        base = anchor + np.log(-np.expm1(-anchor))
        mean = softplus(base + g[:, 0])
        tau = .01 + .99 * sigmoid(g[:, 1])
        if old_u is None:
            current = softplus(base + g[:, 2])
        else:
            loga = -dt / old_tau
            current = np.exp(loga) * old_u - np.expm1(loga) * old_m
        if kind == 'direct':
            prediction = mean
        elif kind == 'stable_instant':
            prediction = current
        else:
            weight = -np.expm1(-.01 / tau) * tau / .01
            prediction = mean + (current - mean) * weight
        for key, value in (('prediction', prediction), ('M', mean), ('tau', tau), ('U', current)):
            result[key][:, t] = value
        old_u, old_m, old_tau = current, mean, tau
    if single:
        result = {k: v[0] for k, v in result.items()}
    main = result if return_components else result['prediction']
    final_state = (hidden[None, ...], old_u, old_m, old_tau)
    return (main, final_state) if return_state else main
