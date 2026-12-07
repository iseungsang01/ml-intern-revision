"""Relabel already selected, saved traces; no inference, selection or statistics."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT/'data/current/figures/manuscript'
IMPORTED = ROOT/'data/current/elice_results_20261207/repository'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def resolve(rel):
    candidates = [IMPORTED/rel]
    if rel.startswith('data/.b73/'):
        candidates.append(ROOT/rel.replace('data/.b73/', 'data/current/runs/b73/'))
    return next(p for p in candidates if p.is_file())


def main():
    manifest = json.loads((ROOT/'data/current/figures/manifest.json').read_text(encoding='utf8'))
    sources = manifest['source_files']
    grid = resolve('data/.b73/grid.npz')
    assert sha(grid) == sources['data/.b73/grid.npz']
    with np.load(grid, allow_pickle=False) as z:
        time, truth = z['time'], z['ti']
    cases = []
    for c in manifest['cases']:
        paths = [f"data/.b136/predictions/{c['unit']}/ZERO__TCN_extended.npz",
                 f"data/.b135/predictions/{c['unit']}/ZERO__fast_HGB.npz"]
        arrays = []
        for rel in paths:
            p = resolve(rel)
            assert sha(p) == sources[rel], rel
            with np.load(p, allow_pickle=False) as z:
                arrays.append({k: z[k] for k in ('gi', 'prediction', 'eligible')})
        a, b = arrays
        assert np.array_equal(a['gi'], b['gi']) and np.array_equal(a['eligible'], b['eligible'])
        start, end = [int(np.flatnonzero(a['gi'] == c[k])[0]) for k in ('first_gi', 'last_gi')]
        take = slice(start, end+1)
        gi = a['gi'][take]
        eligible = a['eligible'][take]
        assert int(eligible.sum()) == c['eligible_count']
        t = time[gi]-time[gi[0]]
        assert np.isclose(t[-1], c['duration'])
        cases.append((c, t, truth[gi]/1000, a['prediction'][take]/1000,
                      b['prediction'][take]/1000, eligible))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})

    def draw(ax, case, limit=None):
        c, t, y, pred, fast, eligible = case
        use = np.ones(len(t), bool) if limit is None else t <= limit
        ax.plot(t[use], fast[use], color='#b88332', lw=.9, ls='--', label='Fast-feature boosting')
        ax.plot(t[use], pred[use], color='#3976a6', lw=1.2, label='TCN')
        ax.scatter(t[use & eligible], y[use & eligible], color='#263442', s=3,
                   alpha=.5, zorder=3, label='CES reference')
        ax.set(xlabel='Time since segment start (s)', ylabel=r'$T_i$ (keV)', xlim=(0, t[use][-1]))
        ax.grid(alpha=.15, lw=.5)
        design = dict(zip(('V1_r2_k0', 'V2_s1_k0', 'V3_q3', 'V4a'), ('V1', 'V2', 'V3', 'V4')))[c['unit']]
        ax.set_title(design+' | discharge '+c['shot'], loc='left', fontsize=9)
    OUT.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.5), layout='constrained')
    for ax, case in zip(axes.flat, cases):
        draw(ax, case)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False, fontsize=8)
    fig.savefig(OUT/'tcn_zero_overview_en.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(OUT/'tcn_zero_overview_en.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 4.3), layout='constrained')
    draw(axes[0], cases[0]); draw(axes[1], cases[0], min(1., cases[0][0]['duration']))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False, fontsize=8)
    fig.savefig(OUT/'tcn_zero_detail_en.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    (OUT/'provenance.json').write_text(json.dumps({
        'operation': 'Presentation-only rendering of original selected rows and saved predictions',
        'original_manifest_sha256': sha(ROOT/'data/current/figures/manifest.json'),
        'source_files': sources,
        'new_fits_inference_selection_scoring_or_bootstrap': False,
        'files': {p.name: sha(p) for p in OUT.glob('*.pdf')},
    }, indent=2)+'\n', encoding='utf8')
    print('Rendered English traces; original case selection and predictions unchanged')


if __name__ == '__main__':
    main()
