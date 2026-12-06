"""Causal positive CES-report GRU with a registered 2 x 2 ablation.

The external data builder supplies causal slowing-down filter features.  This
module imposes no thermal energy PDE and identifies no transport coefficient.
The ``hard`` output has an exact visible-anchor limit only at age zero; away
from zero it damps the learned correction by age / (1 + age), in seconds.
The ``soft`` output permits denoising even at age zero.  Both are initialized
at the visible anchor (or TRAIN mean when absent), and neither reads a target.

Input: [batch, time, 39], existing sequence features 0:35, raw PNB/5 at 35,
causal filtered PNB/5 at 36:39.  Only those final three slots are zeroed for
raw arms.  State resets belong to real segment boundaries in the caller.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KINDS = ('raw_soft', 'filtered_soft', 'raw_hard', 'filtered_hard')
WIDTH, HIDDEN = 39, 64


class Model(nn.Module):
    def __init__(self, kind, ti_mu_eV, ti_sd_eV):
        super().__init__()
        if kind not in KINDS:
            raise ValueError('Unknown B123 kind: ' + str(kind))
        if not (np.isfinite(ti_mu_eV) and ti_mu_eV > 0
                and np.isfinite(ti_sd_eV) and ti_sd_eV > 0):
            raise ValueError('Positive finite TRAIN-only Ti mean/SD required')
        self.kind = kind
        self.register_buffer('ti_mu_eV', torch.tensor(float(ti_mu_eV), dtype=torch.float32))
        self.register_buffer('ti_sd_eV', torch.tensor(float(ti_sd_eV), dtype=torch.float32))
        self.recurrent = nn.GRU(WIDTH, HIDDEN, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, HIDDEN),
                                     nn.GELU(approximate='none'), nn.Linear(HIDDEN, 1))
        nn.init.zeros_(self.readout[3].weight)
        nn.init.zeros_(self.readout[3].bias)

    def _inputs(self, x):
        if x.ndim != 3 or x.shape[-1] != WIDTH:
            raise ValueError('Expected [batch, time, 39]')
        if self.kind.startswith('raw_'):
            return torch.cat((x[..., :36], torch.zeros_like(x[..., 36:])), dim=-1)
        return x

    def _output(self, x, h):
        has = x[..., 18] > .5
        anchor = torch.where(has, x[..., 16] * self.ti_sd_eV + self.ti_mu_eV,
                             self.ti_mu_eV) / 1000.
        # No clipping or imputation of invalid visible anchors.  Such inputs
        # violate the registered positive-anchor contract and fail loudly.
        if not bool(torch.all(torch.isfinite(anchor) & (anchor > 0))):
            raise ValueError('Nonpositive or nonfinite visible CES anchor')
        base = anchor + torch.log(-torch.expm1(-anchor))
        delta = self.readout(h).squeeze(-1)
        if self.kind.endswith('_hard'):
            age = torch.expm1(x[..., 17])
            if not bool(torch.all(torch.isfinite(age) & (age >= 0))):
                raise ValueError('Nonfinite or negative CES age')
            gain = torch.where(has, age / (1. + age), torch.ones_like(age))
            delta = gain * delta
        return F.softplus(base + delta)

    def forward(self, x, lengths=None):
        """Return [batch, time] keV; caller masks right padding in the loss.

        Right padding never changes earlier predictions of this unidirectional
        GRU.  ``lengths`` is accepted for caller compatibility, not used to pack.
        """
        h, _ = self.recurrent(self._inputs(x))
        return self._output(x, h)

    def forward_step(self, x, state=None):
        """Consume one actual row and return [batch] keV plus GRU state.

        Input may be [batch, 39] or [batch, 1, 39].  State is [1, batch, 64]
        and remains attached to autograd; truncation, if any, is the caller's.
        """
        if x.ndim == 2:
            x = x[:, None, :]
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError('forward_step requires exactly one time row')
        h, state = self.recurrent(self._inputs(x), state)
        return self._output(x, h)[:, 0], state


def numpy_forward(weights, x, kind, ti_mu_eV=None, ti_sd_eV=None,
                  state=None, return_state=False):
    """Independent float64 GRU/LayerNorm/exact-GELU replay, without torch ops.

    ``weights`` is a NumPy-valued state_dict; normalization buffers are read
    from it unless both scalar values are explicitly provided.  ``x`` can be
    one [time, 39] segment or [batch, time, 39], including right padding.  A
    supplied state has shape [1, batch, 64].  Return predictions in keV; when
    requested, also return final state with the same GRU shape.  All recurrent
    timesteps are computed, not merely selected/scored rows.
    """
    from scipy.special import erf

    if kind not in KINDS:
        raise ValueError('Unknown B123 kind: ' + str(kind))
    a = np.asarray(x, dtype=np.float64)
    single = a.ndim == 2
    if single:
        a = a[None, ...]
    if a.ndim != 3 or a.shape[-1] != WIDTH:
        raise ValueError('Expected [time, 39] or [batch, time, 39]')
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite sequence input')
    w = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
    mu = float(w['ti_mu_eV']) if ti_mu_eV is None else float(ti_mu_eV)
    sd = float(w['ti_sd_eV']) if ti_sd_eV is None else float(ti_sd_eV)
    if not (np.isfinite(mu) and mu > 0 and np.isfinite(sd) and sd > 0):
        raise ValueError('Positive finite TRAIN-only Ti mean/SD required')
    b, n, _ = a.shape
    h = np.zeros((b, HIDDEN), dtype=np.float64)
    if state is not None:
        st = np.asarray(state, dtype=np.float64)
        if st.shape != (1, b, HIDDEN) or not np.isfinite(st).all():
            raise ValueError('Invalid GRU state')
        h = st[0].copy()
    inputs = a.copy()
    if kind.startswith('raw_'):
        inputs[..., 36:] = 0.
    out = np.empty((b, n), dtype=np.float64)

    def sigmoid(v):
        return np.exp(-np.logaddexp(0., -v))

    for t in range(n):
        ix = inputs[:, t] @ w['recurrent.weight_ih_l0'].T + w['recurrent.bias_ih_l0']
        hx = h @ w['recurrent.weight_hh_l0'].T + w['recurrent.bias_hh_l0']
        ir, iz, inn = np.split(ix, 3, axis=-1)
        hr, hz, hn = np.split(hx, 3, axis=-1)
        reset, update = sigmoid(ir + hr), sigmoid(iz + hz)
        candidate = np.tanh(inn + reset * hn)
        h = (1. - update) * candidate + update * h
        centered = h - h.mean(axis=-1, keepdims=True)
        norm = centered / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
        norm = norm * w['readout.0.weight'] + w['readout.0.bias']
        hidden = norm @ w['readout.1.weight'].T + w['readout.1.bias']
        hidden = .5 * hidden * (1. + erf(hidden / np.sqrt(2.)))
        delta = (hidden @ w['readout.3.weight'].T + w['readout.3.bias'])[:, 0]
        row = a[:, t]
        has = row[:, 18] > .5
        anchor = np.where(has, row[:, 16] * sd + mu, mu) / 1000.
        if not (np.isfinite(anchor).all() and (anchor > 0).all()):
            raise ValueError('Nonpositive or nonfinite visible CES anchor')
        latent = anchor + np.log(-np.expm1(-anchor))
        if kind.endswith('_hard'):
            age = np.expm1(row[:, 17])
            if not (np.isfinite(age).all() and (age >= 0).all()):
                raise ValueError('Nonfinite or negative CES age')
            delta *= np.where(has, age / (1. + age), 1.)
        latent += delta
        # Match PyTorch softplus(beta=1, threshold=20), including its branch.
        out[:, t] = np.where(latent > 20., latent, np.logaddexp(0., latent))
    prediction = out[0] if single else out
    return (prediction, h[None, ...]) if return_state else prediction
