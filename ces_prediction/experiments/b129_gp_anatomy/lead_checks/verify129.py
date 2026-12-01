"""B129 independent recomputation (different code path from kernel_dt129.py / anatomy129.py / gpw129.py).

(a) Part K: full-population skills and the first/last-bin skill points and K1-K4 points from the B126 npz with plain
    numpy sums and inline right-closed bin masks.
(b) Part A, every design: on rule D10 the C1-C6 points, every fixed-grid skill point over GP and over TX and the C4
    shot-cluster interval; on the second judged rule D300 (common129.VARIANT_RULES) the C5/C6 points. The GP
    weights (and A^-1 1) of every 'gp' row are recomputed with
    numpy.linalg.solve on (K0 + (noise + jitter) I) from an inline Matern-3/2 formula, using only the stored selected
    ls/noise and neighbour rows of data/.b129/weights_{rule}.npz; the grid oracle re-evaluates the 20 grid
    predictions the same way. Truth, stored causal GP and stored TX are read directly from the npz files. The scope
    is written at the head of the md (SCOPE).
(c) LSTM table (V1_r2_k0): the stored LSTM VAL files read directly, rows mapped through row_codes; MSE and skill
    points on every rule, signed-mean points on the C1/C3 rows of D10.
Compares with the json within VERIFY_RTOL (relative) and writes docs/paper/b129_lead_checks.md; exit 1 on any FAIL.

    py ces_prediction/experiments/b129_gp_anatomy/lead_checks/verify129.py
"""
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common129 as C  # noqa: E402  (paths, constants, json/text writers only)
import baselines_interpolation as BI  # noqa: E402  (constants cross-check only)

LS = (0.005, 0.01, 0.02, 0.04, 0.08)
NOISE = (1e-4, 1e-3, 1e-2, 1e-1)
JITTER = 1e-8
EDGES = (0.0, 15.0, 25.0, 35.0, 55.0, 105.0, float('inf'))
TARGETS = ('CES_TI', 'CES_VT')
CONTRASTS = (('matern52', 'matern32'), ('matern32_plus_matern52', 'matern32'))


def matern32(d, ls):
    a = np.sqrt(3.0) * d / ls
    return (1.0 + a) * np.exp(-a)


class Checks:
    def __init__(self):
        self.rows = []

    def compare(self, name, ref, got):
        if ref is None:
            self.rows.append((name, '-', '%.10g' % got if got is not None else '-', '-', 'SKIP (NOT READ in json)'))
            return
        if got is None:
            self.rows.append((name, '%.10g' % float(ref), '-', '-', 'FAIL'))
            return
        ref, got = float(ref), float(got)
        diff = abs(ref - got)
        ok = diff <= C.VERIFY_RTOL * max(abs(ref), abs(got), 1e-12)
        self.rows.append((name, '%.10g' % ref, '%.10g' % got, '%.3e' % diff, 'PASS' if ok else 'FAIL'))

    def exact(self, name, ref, got):
        ok = int(ref) == int(got)
        self.rows.append((name, str(int(ref)), str(int(got)), str(abs(int(ref) - int(got))), 'PASS' if ok else 'FAIL'))

    def info(self, name, value):
        self.rows.append((name, '-', '%.3e' % value, '-', 'INFO'))

    @property
    def failed(self):
        return any(r[4] == 'FAIL' for r in self.rows)


def bin_masks(dt):
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        out.append((dt > lo) if hi == float('inf') else ((dt > lo) & (dt <= hi)))
    return out


def skill(se_v, se_b):
    return 1.0 - float(np.sum(se_v)) / float(np.sum(se_b))


def part_k(ck):
    rep126 = C.load_json(C.B126_JSON)
    kd = C.load_json(C.KDT_JSON)
    with np.load(C.require(C.B126_NPZ), allow_pickle=False) as z:
        for T in TARGETS:
            dt = np.asarray(z['%s_dt_ms' % T], dtype=np.float64)
            masks = bin_masks(dt)
            for v, b in CONTRASTS:
                key = '%s_vs_%s' % (v, b)
                se_v = np.asarray(z['%s_se_%s' % (T, v)], dtype=np.float64)
                se_b = np.asarray(z['%s_se_%s' % (T, b)], dtype=np.float64)
                ck.compare('K %s %s full-population skill vs b126_kernel.json' % (T, key),
                           rep126['per_target'][T]['contrasts'][key]['skill_point'], skill(se_v, se_b))
                rows = kd['per_target'][T]['contrasts'][key]
                labels = [r['bin_ms'] for r in rows]
                st = next(s for s in kd['statements'].values() if s['target'] == T and s['contrast'] == key)
                first = 0
                last = labels.index(st['last_bin']) if st.get('last_bin') in labels else None
                for j in [first] + ([last] if last is not None else []):
                    ck.exact('K %s %s bin %s rows' % (T, key, labels[j]), rows[j]['n_rows'], int(masks[j].sum()))
                    bs = rows[j]['bootstrap']
                    if isinstance(bs, dict):
                        ck.compare('K %s %s bin %s skill' % (T, key, labels[j]), bs['skill_point'],
                                   skill(se_v[masks[j]], se_b[masks[j]]))
                if last is not None and st['point'] is not None:
                    d = skill(se_v[masks[last]], se_b[masks[last]]) - skill(se_v[masks[first]], se_b[masks[first]])
                    ck.compare('K %s %s statement D point' % (T, key), st['point'], d)


def recompute_weights(t_nb, v_nb, target, ls_sel, noise_sel):
    """For rows with m neighbours: selected weights (n, m), selected A^-1 1 (n, m), mu, and the 20 grid predictions
    (n, 20)."""
    n, m = t_nb.shape
    mu = v_nb.mean(axis=1)
    dev = v_nb - mu[:, None]
    dist = np.abs(t_nb[:, :, None] - t_nb[:, None, :])
    dist_star = np.abs(t_nb - target[:, None])
    eye = np.eye(m)[None, :, :]
    ones = np.ones((n, m, 1))
    w_sel = np.full((n, m), np.nan)
    u_sel = np.full((n, m), np.nan)
    pred_grid = np.full((n, len(LS) * len(NOISE)), np.nan)
    g = 0
    for ls in LS:
        k0 = matern32(dist, ls)
        ks = matern32(dist_star, ls)
        for noise in NOISE:
            A = k0 + (noise + JITTER) * eye
            w = np.linalg.solve(A, ks[:, :, None])[:, :, 0]
            pred_grid[:, g] = mu + np.sum(w * dev, axis=1)
            hit = (ls_sel == ls) & (noise_sel == noise)
            if hit.any():
                w_sel[hit] = w[hit]
                u_sel[hit] = np.linalg.solve(A[hit], ones[hit])[:, :, 0]
            g += 1
    return w_sel, u_sel, mu, pred_grid


def cluster_ratio_interval(clus, num, den, name):
    """Shot-cluster percentile interval of sum(num)/sum(den), written here without common129: per-cluster sums over
    the sorted unique clusters, draws from default_rng([A_SEED, crc32(name)]), B = A_BOOT_B."""
    uniq, inv = np.unique(clus, return_inverse=True)
    sn = np.bincount(inv, weights=num, minlength=len(uniq))
    sd = np.bincount(inv, weights=den, minlength=len(uniq))
    rng = np.random.default_rng([int(C.A_SEED), zlib.crc32(name.encode())])
    draws = rng.integers(0, len(uniq), size=(int(C.A_BOOT_B), len(uniq)))
    r = sn[draws].sum(axis=1) / sd[draws].sum(axis=1)
    r = r[np.isfinite(r)]
    lo, hi = np.percentile(r, [2.5, 97.5])
    return float(lo), float(hi)


def part_a(ck):
    ana = C.load_json(C.ANA_JSON)
    with np.load(C.require(C.ROWS_NPZ), allow_pickle=False) as z:
        rows_npz = {'tg': np.asarray(z['tg_F'], dtype=np.float64), 'gi': np.asarray(z['gi'], dtype=np.int64),
                    'clus': np.asarray(z['clus'])}
    with np.load(C.require(C.GRID_NPZ), allow_pickle=False) as z:
        grid_npz = {'tm': np.asarray(z['time'], dtype=np.float64), 'ti': np.asarray(z['ti'], dtype=np.float64)}
    codes_sorted = load_codes()
    for rule in C.VARIANT_RULES:
        part_a_rule(ck, ana, rule, rows_npz, grid_npz, full=(rule == C.STATEMENT_RULE), codes_sorted=codes_sorted)
    part_lstm(ck, ana, rows_npz, codes_sorted)


def variant_key(key, rule):
    """json key of C5/C6 on a rule of VARIANT_RULES, written here without anatomy129."""
    return key if rule == C.STATEMENT_RULE else '%s_%s' % (key, rule)


def part_a_rule(ck, ana, rule, rows_npz, grid_npz, full, codes_sorted):
    """full (STATEMENT_RULE): C1-C6, the C4 interval, every fixed grid point and the LSTM points on the C1/C3 rows;
    otherwise the C5/C6 points only."""
    wpath = C.require(C.OUT / ('weights_%s.npz' % rule))
    with np.load(wpath, allow_pickle=False) as z:
        W = {k: z[k] for k in ('U', 'case', 'ls', 'noise', 'nbr', 'R_c', 'S_c')}
    tg, gi, clus_all = rows_npz['tg'], rows_npz['gi'], rows_npz['clus']
    tm, ti = grid_npz['tm'], grid_npz['ti']
    with np.load(C.require(C.INPUTS_DIR / ('%s.npz' % rule)), allow_pickle=False) as z:
        G = np.asarray(z['G'], dtype=np.float64)
    for unit in C.UNITS:
        path = C.no_test(C.TREES / unit / ('%s__F__val.npz' % rule))
        with np.load(C.require(path), allow_pickle=False) as z:
            idx = np.asarray(z['idx']).astype(np.int64)
            est = np.asarray(z['est'], dtype=np.float64)
        est = est[:, 0] if est.ndim == 2 else est
        pos = np.searchsorted(W['U'], idx)
        if not np.array_equal(W['U'][np.minimum(pos, len(W['U']) - 1)], idx):
            raise SystemExit('FATAL: VAL rows of %s not in the weights cache' % unit)
        y = tg[idx]
        e_gp = G[idx] - y
        e_tx = est - y
        se_gp, se_tx = e_gp ** 2, e_tx ** 2
        se_or = se_gp.copy()
        p_hp = G[idx].copy()
        p_ok = G[idx].copy()
        pg_all = np.tile(G[idx][:, None], (1, len(LS) * len(NOISE)))
        R_c = np.zeros(len(idx))
        S_c = np.zeros(len(idx))
        a_all = np.full(len(idx), np.nan)
        b_all = np.full(len(idx), np.nan)
        nbr = W['nbr'][pos]
        gp = W['case'][pos] == 0
        cnt = (nbr >= 0).sum(axis=1)
        for m in np.unique(cnt[gp]):
            rows = np.flatnonzero(gp & (cnt == m))
            nb = nbr[rows, :m]
            t_nb, v_nb = tm[nb], ti[nb]
            w, u1, mu, pg = recompute_weights(t_nb, v_nb, tm[gi[idx[rows]]], W['ls'][pos][rows],
                                              W['noise'][pos][rows])
            o = np.argsort(t_nb, axis=1, kind='stable')
            vs = np.take_along_axis(v_nb, o, axis=1)
            ws = np.take_along_axis(w, o, axis=1)
            H, v2 = vs[:, -1], vs[:, -2]
            a = ws[:, -1] + ws[:, -2]
            b = -ws[:, -2]
            a_all[rows], b_all[rows] = a, b
            R_c[rows] = -(1.0 - a) * (H - mu)
            S_c[rows] = b * (H - v2)
            se_or[rows] = np.nanmin((pg - y[rows, None]) ** 2, axis=1)
            fin = np.isfinite(pg)
            pg_all[rows] = np.where(fin, pg, G[idx][rows, None])
            p_hp[rows] = H + np.sum(w * (v_nb - H[:, None]), axis=1)
            m_gls = np.sum(u1 * v_nb, axis=1) / np.sum(u1, axis=1)
            p_ok[rows] = m_gls + np.sum(w * (v_nb - m_gls[:, None]), axis=1)
        ck.info('A %s %s cached vs recomputed max |R_c| diff (eV)' % (unit, rule),
                float(np.max(np.abs(W['R_c'][pos] - R_c))) if len(idx) else 0.0)
        for k, p in (('C5', p_hp), ('C6', p_ok)):
            se = (p - y) ** 2
            rec = ana['statements'][variant_key(k, rule)]['per_design'][unit]
            ck.compare('A %s %s %s point (skill over GP)' % (unit, rule, k), rec['point'], skill(se, se_gp))
            ck.compare('A %s %s %s point (skill over TX)' % (unit, rule, k), rec['over_tx']['point'],
                       skill(se, se_tx))
        if not full:
            continue
        per = {k: ana['statements'][k]['per_design'][unit] for k in ('C1', 'C2', 'C3', 'C4')}
        r_sel = (np.abs(R_c) > C.C_THRESHOLD_EV) & (a_all < 1.0)
        s_sel = (np.abs(S_c) > C.C_THRESHOLD_EV) & (b_all > 0.0)
        sr, ss = np.sign(R_c), np.sign(S_c)
        parts = {'C1': (r_sel, e_gp * sr), 'C2': (r_sel, (e_tx - e_gp) * sr), 'C3': (s_sel, e_gp * ss)}
        for k, (sel, x) in parts.items():
            if per[k].get('n_rows') is not None:
                ck.exact('A %s %s rows' % (unit, k), per[k]['n_rows'], int(sel.sum()))
            ck.compare('A %s %s point' % (unit, k), per[k]['point'], float(np.mean(x[sel])) if sel.any() else None)
        if unit == C.LSTM_UNIT:
            lstm_rows_points(ck, ana, rule, idx, y, e_gp, e_tx, R_c, S_c, r_sel, s_sel, codes_sorted)
        ck.compare('A %s C4 point' % unit, per['C4']['point'],
                   (float(np.sum(se_or)) - float(np.sum(se_tx))) / float(np.sum(se_gp)))
        lo, hi = cluster_ratio_interval(clus_all[idx], se_or - se_tx, se_gp, '%s|%s|C4' % (unit, rule))
        ck.compare('A %s C4 cluster interval lower' % unit, per['C4']['ci95'][0], lo)
        ck.compare('A %s C4 cluster interval upper' % unit, per['C4']['ci95'][1], hi)
        fg = ana['results'][unit][rule].get('fixed_grid') or []
        if len(fg) != len(LS) * len(NOISE):
            ck.exact('A %s fixed grid points in json' % unit, len(LS) * len(NOISE), len(fg))
        for j, g in enumerate(fg):
            se = (pg_all[:, j] - y) ** 2
            ck.compare('A %s fixed grid ls=%g noise=%g skill over GP' % (unit, g['ls'], g['noise']),
                       g['skill_over_gp']['point'], skill(se, se_gp))
            ck.compare('A %s fixed grid ls=%g noise=%g skill over TX' % (unit, g['ls'], g['noise']),
                       g['skill_over_tx']['point'], skill(se, se_tx))


def lstm_errors(rule, idx, y, codes_sorted):
    """Errors of the stored LSTM VAL predictions on the R rows idx (in that order), mapped through row_codes with
    its own sort (not row_inverse as anatomy129 does). codes_sorted = (order, codes[order])."""
    order, sorted_codes = codes_sorted
    out = {}
    for model, folder in C.LSTM_MODELS:
        path = C.no_test(C.ROOT / folder / 'val' / ('%s_%s.npz' % (C.LSTM_UNIT, rule)))
        with np.load(C.require(path), allow_pickle=False) as z:
            anon = np.asarray(z['idx']).astype(np.int64)
            pred = np.asarray(z['prediction'], dtype=np.float64)
        j = np.searchsorted(sorted_codes, anon)
        if not np.array_equal(sorted_codes[np.minimum(j, len(sorted_codes) - 1)], anon):
            raise SystemExit('FATAL: LSTM codes of %s not in row_codes' % model)
        rows = order[j]
        lookup = {int(r): k for k, r in enumerate(rows)}
        if len(lookup) != len(idx) or any(int(r) not in lookup for r in idx):
            raise SystemExit('FATAL: LSTM rows of %s/%s differ from the TX rows' % (model, rule))
        out[model] = pred[np.array([lookup[int(r)] for r in idx], dtype=np.int64)] - y
    return out


def load_codes():
    m = C.load_json(C.PRIVATE_MAP)
    codes = np.asarray(m['row_codes'], dtype=np.int64)
    order = np.argsort(codes, kind='stable')
    return order, codes[order]


def part_lstm(ck, ana, rows_npz, codes_sorted):
    """Every rule: MSE and skill points over TX and over GP of each stored LSTM on V1_r2_k0."""
    L = ana['lstm']
    tg = rows_npz['tg']
    for rule in C.RULES:
        with np.load(C.require(C.INPUTS_DIR / ('%s.npz' % rule)), allow_pickle=False) as z:
            G = np.asarray(z['G'], dtype=np.float64)
        path = C.no_test(C.TREES / C.LSTM_UNIT / ('%s__F__val.npz' % rule))
        with np.load(C.require(path), allow_pickle=False) as z:
            idx = np.asarray(z['idx']).astype(np.int64)
            est = np.asarray(z['est'], dtype=np.float64)
        est = est[:, 0] if est.ndim == 2 else est
        y = tg[idx]
        se_gp, se_tx = (G[idx] - y) ** 2, (est - y) ** 2
        rec = L['per_rule'][rule]
        ck.exact('L %s %s rows' % (C.LSTM_UNIT, rule), rec['n_rows'], len(idx))
        for model, e in lstm_errors(rule, idx, y, codes_sorted).items():
            se = e ** 2
            ck.compare('L %s %s MSE' % (rule, model), rec['mse'][model], float(np.mean(se)))
            ck.compare('L %s %s skill over TX point' % (rule, model), rec['models'][model]['skill_over_tx']['point'],
                       skill(se, se_tx))
            ck.compare('L %s %s skill over GP point' % (rule, model), rec['models'][model]['skill_over_gp']['point'],
                       skill(se, se_gp))


def lstm_rows_points(ck, ana, rule, idx, y, e_gp, e_tx, R_c, S_c, r_sel, s_sel, codes_sorted):
    """D10, V1_r2_k0: the points of the signed means on the C1 and C3 rows (LSTM and the TX values not in C1-C3)."""
    sr = ana['lstm']['per_rule'][rule]['statement_rows']
    E = lstm_errors(rule, idx, y, codes_sorted)
    for key, sel, sg in (('C1', r_sel, np.sign(R_c)), ('C3', s_sel, np.sign(S_c))):
        arms = sr[key + '_rows']['arms']
        ck.exact('L %s %s rows' % (rule, key), sr[key + '_rows']['n_rows'], int(sel.sum()))
        pairs = [('TX e', arms['TX']['e'], e_tx * sg)]
        if key == 'C3':
            pairs.append(('TX minus GP', arms['TX']['minus_gp'], (e_tx - e_gp) * sg))
        for model, e in E.items():
            pairs += [('%s e' % model, arms[model]['e'], e * sg), ('%s minus GP' % model, arms[model]['minus_gp'],
                                                                  (e - e_gp) * sg)]
        for label, rec, x in pairs:
            ck.compare('L %s %s rows %s point' % (rule, key, label), rec.get('point'),
                       float(np.mean(x[sel])) if sel.any() else None)


SCOPE = ('Scope: independent of anatomy129/gpw129 are the weight arithmetic (numpy.linalg.solve, inline Matern-3/2), '
         'the decomposition, the row selections and points of C1-C3, the points of C4, of C5/C6 on every judged rule '
         '(%s; over GP and over TX) and of every fixed grid point (over GP and over TX), and the shot-cluster '
         'interval of C4 (own per-cluster sums, same registered rng name). Taken from the caches '
         'data/.b129/weights_{rule}.npz of those rules and therefore NOT checked independently here: the neighbour '
         'rows (nbr), the case and the LML selection of (ls, noise); the replay gates of anatomy129 check them '
         'against the stored G, H and age. Intervals other than C4, the strata and the rules other than %s are not '
         'recomputed; on %s only the C5/C6 points are. LSTM table (%s only): on every rule the row count, MSE and '
         'skill points over TX and over GP of each stored LSTM, and on D10 the points of the signed means on the C1 '
         'and C3 rows, with the anonymous row codes mapped through row_codes and an own sort (anatomy129 uses '
         'row_inverse); the LSTM intervals and strata are not recomputed.'
         % (', '.join(C.VARIANT_RULES), ', '.join(C.VARIANT_RULES), ', '.join(C.VARIANT_RULES[1:]), C.LSTM_UNIT))


def render(ck):
    lines = ['# B129 lead checks (independent recomputation)', '',
             'Written by lead_checks/verify129.py. Relative tolerance %g; counts exact.' % C.VERIFY_RTOL, '',
             SCOPE, '',
             '| check | json | recomputed | abs diff | result |', '|---|---|---|---|---|']
    for r in ck.rows:
        lines.append('| %s | %s | %s | %s | %s |' % r)
    lines += ['', 'Overall: %s' % ('FAILED' if ck.failed else 'PASS'), '']
    return '\n'.join(lines)


def main():
    if (LS, NOISE, JITTER) != (BI._GP_LS_GRID, BI._GP_NOISE_GRID, BI._GP_JITTER):
        raise SystemExit('FATAL: inline GP grid differs from baselines_interpolation')
    if list(EDGES[1:-1]) != list(C.K_BIN_EDGES_MS):
        raise SystemExit('FATAL: inline dt edges differ from K_BIN_EDGES_MS')
    ck = Checks()
    part_k(ck)
    part_a(ck)
    C.save_text(C.CHECKS_MD, render(ck))
    n_fail = sum(r[4] == 'FAIL' for r in ck.rows)
    print('B129 lead checks: %d rows, %d failing -> docs/paper/b129_lead_checks.md' % (len(ck.rows), n_fail),
          flush=True)
    if ck.failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
