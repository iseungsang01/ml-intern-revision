"""B125 F-only loss and latent-observer candidates, not B90 reproductions.

The learned observer assimilates latent pseudo-observations on each actual row;
its diagonal variance is neither calibrated CES noise nor physical uncertainty.
Repeated visible CES features are not claimed to be independent measurements.
All GRU loss arms share the same two-output head and seeded initialization.
Observer parameter counts differ from GRU counts and must be reported.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KINDS = ('direct', 'huber', 'student', 'gaussian', 'observer_discrete', 'observer_continuous')
WIDTH, HIDDEN = 39, 64
VAR_MIN, VAR_MAX, NOISE_FLOOR = 1e-8, 1e4, 1e-4
LOSS_DESCRIPTIONS = {
    'direct': 'Mean squared error in TRAIN-SD-normalized Ti units; no factor 1/2.',
    'huber': 'Huber delta=1: 0.5*e^2 for |e|<=1, otherwise |e|-0.5.',
    'student': 'Fixed df=4, scale=1 Student-t loss 2.5*log1p(e^2/4); additive constant omitted.',
    'gaussian': '0.5*(logvar+e^2*exp(-logvar)); logvar clipped [-8,8] in normalized units; additive constant omitted.',
    'observer_discrete': 'Mean squared error in TRAIN-SD-normalized Ti units; no factor 1/2.',
    'observer_continuous': 'Mean squared error in TRAIN-SD-normalized Ti units; no factor 1/2.',
}


class Model(nn.Module):
    def __init__(self, kind, ti_mu_eV, ti_sd_eV):
        super().__init__()
        if kind not in KINDS:
            raise ValueError('Unknown B125 kind: ' + str(kind))
        if not (np.isfinite(ti_mu_eV) and ti_mu_eV > 0
                and np.isfinite(ti_sd_eV) and ti_sd_eV > 0):
            raise ValueError('Positive finite TRAIN-only Ti mean/SD required')
        self.kind = kind
        self.latest_logvar = None
        self.register_buffer('ti_mu_eV', torch.tensor(float(ti_mu_eV), dtype=torch.float32))
        self.register_buffer('ti_sd_eV', torch.tensor(float(ti_sd_eV), dtype=torch.float32))
        if kind.startswith('observer_'):
            self.drive = nn.Linear(WIDTH, HIDDEN)
            self.observation = nn.Linear(WIDTH, HIDDEN)
            self.obs_noise = nn.Linear(WIDTH, HIDDEN)
            transition = math.atanh(.9) if kind == 'observer_discrete' else math.log(math.expm1(10.))
            self.transition = nn.Parameter(torch.full((HIDDEN,), transition))
            self.process = nn.Parameter(torch.full((HIDDEN,), -4.))
        else:
            self.recurrent = nn.GRU(WIDTH, HIDDEN, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, HIDDEN),
                                     nn.GELU(approximate='none'), nn.Linear(HIDDEN, 2))
        nn.init.zeros_(self.readout[3].weight)
        nn.init.zeros_(self.readout[3].bias)

    @staticmethod
    def _check_x(x):
        if x.ndim != 3 or x.shape[-1] != WIDTH or x.shape[1] < 1:
            raise ValueError('Expected nonempty [batch,time,39]')

    def _output(self, x, hidden):
        has = x[..., 18] > .5
        anchor = torch.where(has, x[..., 16] * self.ti_sd_eV + self.ti_mu_eV,
                             self.ti_mu_eV) / 1000.
        if not bool(torch.all(torch.isfinite(anchor) & (anchor > 0))):
            raise ValueError('Nonpositive or nonfinite visible CES anchor')
        base = anchor + torch.log(-torch.expm1(-anchor))
        g = self.readout(hidden)
        self.latest_logvar = g[..., 1].clamp(-8., 8.) if self.kind == 'gaussian' else None
        return F.softplus(base + g[..., 0])

    def _observer_sequence(self, x, state=None):
        # Neural projections are batched; only the diagonal state recursion is
        # chronological.  No state is copied to CPU or detached from the graph.
        drive = torch.tanh(self.drive(x))
        observation = torch.tanh(self.observation(x))
        noise = F.softplus(self.obs_noise(x)) + NOISE_FLOOR
        q = F.softplus(self.process) + NOISE_FLOOR
        if self.kind == 'observer_continuous':
            dt = torch.expm1(x[..., 15])
            if not bool(torch.all(torch.isfinite(dt) & (dt >= 0))):
                raise ValueError('Nonfinite or negative interval duration')
            loga = -dt[..., None] * F.softplus(self.transition)
            transition = torch.exp(loga)
            added_variance = q * (-torch.expm1(2. * loga))
        else:
            transition = torch.tanh(self.transition)
        if state is None:
            mean = x.new_zeros((x.shape[0], HIDDEN))
            variance = x.new_ones((x.shape[0], HIDDEN))
        else:
            if len(state) != 2:
                raise ValueError('Expected observer (mean,variance) state')
            mean, variance = state
            if mean.shape != (x.shape[0], HIDDEN) or variance.shape != mean.shape:
                raise ValueError('Invalid observer state shape')
        outputs = []
        for t in range(x.shape[1]):
            a = transition[:, t] if self.kind == 'observer_continuous' else transition
            prior = a * mean + (1. - a.abs()) * drive[:, t]
            pv = a.square() * variance + (added_variance[:, t] if self.kind == 'observer_continuous' else q)
            gain = pv / (pv + noise[:, t])
            mean = prior + gain * (observation[:, t] - prior)
            variance = ((1. - gain) * pv).clamp(VAR_MIN, VAR_MAX)
            outputs.append(mean)
        return torch.stack(outputs, dim=1), (mean, variance)

    def forward(self, x, lengths=None):
        """Return [batch,time] positive keV; caller masks right padding.

        Padding does not affect earlier outputs.  Observer padding still makes
        latent updates, so a padded final state must never resume a real segment.
        """
        self._check_x(x)
        if self.kind.startswith('observer_'):
            hidden, _ = self._observer_sequence(x)
        else:
            hidden, _ = self.recurrent(x)
        return self._output(x, hidden)

    def forward_step(self, x, state=None):
        """Consume [batch,39] or [batch,1,39]; return [batch] keV and state.

        GRU state: [1,batch,64]. Observer state: (mean,variance), each [batch,64].
        State resets at actual segment boundaries, not CES reporting events.
        """
        if x.ndim == 2:
            x = x[:, None, :]
        self._check_x(x)
        if x.shape[1] != 1:
            raise ValueError('forward_step requires one actual time row')
        if self.kind.startswith('observer_'):
            hidden, state = self._observer_sequence(x, state)
        else:
            hidden, state = self.recurrent(x, state)
        prediction = self._output(x, hidden)[:, 0]
        if self.latest_logvar is not None:
            self.latest_logvar = self.latest_logvar[:, 0]
        return prediction, state


def training_loss(pred, target, sd, mask, kind, model):
    """Masked objective; pred/target/sd are keV, e is TRAIN-SD normalized.

    Call immediately after the corresponding forward: Gaussian latest_logvar
    retains that forward's graph. Missing target entries never enter the loss.
    """
    if kind not in KINDS or model.kind != kind:
        raise ValueError('Loss/model kind mismatch')
    if pred.shape != target.shape or mask.shape != pred.shape or mask.dtype != torch.bool:
        raise ValueError('Prediction, target and boolean mask shapes must match')
    if not bool(mask.any()):
        raise ValueError('No observed F targets in this batch')
    scale = torch.as_tensor(sd, dtype=pred.dtype, device=pred.device)
    if scale.numel() != 1 or not bool(torch.isfinite(scale) & (scale > 0)):
        raise ValueError('Positive finite scalar TRAIN SD in keV required')
    e = (pred[mask] - target[mask]) / scale
    if kind == 'huber':
        ae = e.abs()
        terms = torch.where(ae <= 1., .5 * e.square(), ae - .5)
    elif kind == 'student':
        terms = 2.5 * torch.log1p(e.square() / 4.)
    elif kind == 'gaussian':
        if model.latest_logvar is None or model.latest_logvar.shape != pred.shape:
            raise ValueError('Gaussian variance must come from matching forward')
        lv = model.latest_logvar[mask]
        terms = .5 * (lv + e.square() * torch.exp(-lv))
    else:
        terms = e.square()
    return terms.mean()


def numpy_forward(weights, x, kind, ti_mu_eV=None, ti_sd_eV=None, return_logvar=False):
    """Independent float64 GRU/observer/head equations, without torch math.

    Input [batch,time,39] returns [batch,time]. A single [time,39] segment is
    also accepted and returns [time]. With return_logvar=True return
    (prediction, logvar); logvar is None for every non-Gaussian model.
    """
    from scipy.special import erf
    if kind not in KINDS:
        raise ValueError('Unknown B125 kind: ' + str(kind))
    a = np.asarray(x, dtype=np.float64)
    single = a.ndim == 2
    if single:
        a = a[None, ...]
    if a.ndim != 3 or a.shape[-1] != WIDTH or a.shape[1] < 1 or not np.isfinite(a).all():
        raise ValueError('Expected finite nonempty [time,39] or [batch,time,39]')
    w = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
    mu = float(w['ti_mu_eV']) if ti_mu_eV is None else float(ti_mu_eV)
    sd = float(w['ti_sd_eV']) if ti_sd_eV is None else float(ti_sd_eV)
    if not (np.isfinite(mu) and mu > 0 and np.isfinite(sd) and sd > 0):
        raise ValueError('Positive finite TRAIN-only Ti mean/SD required')
    batch, length, _ = a.shape
    hidden = np.zeros((batch, HIDDEN), dtype=np.float64)
    variance = np.ones_like(hidden)
    out = np.empty((batch, length), dtype=np.float64)
    logvar = np.empty_like(out) if kind == 'gaussian' else None

    def sigmoid(v):
        return np.exp(-np.logaddexp(0., -v))

    def softplus(v):
        return np.where(v > 20., v, np.logaddexp(0., v))

    if kind.startswith('observer_'):
        q = softplus(w['process']) + 1e-4
        transition = np.tanh(w['transition']) if kind == 'observer_discrete' else softplus(w['transition'])
    for t in range(length):
        row = a[:, t]
        if kind.startswith('observer_'):
            drive = np.tanh(row @ w['drive.weight'].T + w['drive.bias'])
            obs = np.tanh(row @ w['observation.weight'].T + w['observation.bias'])
            noise = softplus(row @ w['obs_noise.weight'].T + w['obs_noise.bias']) + 1e-4
            if kind == 'observer_continuous':
                dt = np.expm1(row[:, 15:16])
                if not (np.isfinite(dt).all() and (dt >= 0).all()):
                    raise ValueError('Invalid interval duration')
                loga = -dt * transition
                coefficient = np.exp(loga)
                process_variance = q * (-np.expm1(2. * loga))
            else:
                coefficient = transition
                process_variance = q
            prior = coefficient * hidden + (1. - np.abs(coefficient)) * drive
            pv = coefficient * coefficient * variance + process_variance
            gain = pv / (pv + noise)
            hidden = prior + gain * (obs - prior)
            variance = np.clip((1. - gain) * pv, 1e-8, 1e4)
        else:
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
        if not (np.isfinite(anchor).all() and (anchor > 0).all()):
            raise ValueError('Nonpositive or nonfinite visible CES anchor')
        out[:, t] = softplus(anchor + np.log(-np.expm1(-anchor)) + g[:, 0])
        if logvar is not None:
            logvar[:, t] = np.clip(g[:, 1], -8., 8.)
    if single:
        out = out[0]
        logvar = None if logvar is None else logvar[0]
    return (out, logvar) if return_logvar else out
