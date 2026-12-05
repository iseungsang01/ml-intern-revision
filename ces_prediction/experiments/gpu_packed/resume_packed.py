"""Registered packed GPU continuation, with discarded real-TRAIN qualification."""
from pathlib import Path
import argparse
import copy
import ctypes
import inspect
import os
import statistics
import sys
import time
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / 'gpu_author_resume'))
import step_resume as S
import packed as P

BASE_WORKER = S.worker


def qualify(ctx, initial, segments, dev, G):
    """Original-vs-packed, same GPU/kernel/dropout/seed, two real TBPTT chunks."""
    O = G.O
    family = 'TCN' if hasattr(initial, 'blocks') else 'LSTM'
    key = (ctx.prepared['artifact_sha256'], family)
    if key in G.PACKED_QUALIFIED:
        return G.PACKED_QUALIFIED[key]
    chosen = []
    for s in segments:
        if len(s['gi']) >= 64 and O.labels(ctx, s)[1][:64].any():
            n = 64 - (len(chosen) % 4) * 7
            if not O.labels(ctx, s)[1][:n].any():
                continue
            chosen.append({**s, 'gi': s['gi'][:n], 'x': s['x'][:n]})
        if len(chosen) == 16:
            break
    assert len(chosen) == 16
    small = copy.copy(ctx)
    small.prepared = {**ctx.prepared, 'train': {'D10': chosen}}
    # The original native routine is executed verbatim apart from artifact routing,
    # one discarded batch/epoch, qualification recursion removal and instrumentation.
    original = G.PACKED_BASE_GPU_SOURCE(inspect.getsource(G.R.BASE_NATIVE))
    original = original.replace('for epoch in range(8):', 'for epoch in range(1):')
    original = original.replace('folder.mkdir(parents=True);', '')
    original = original.replace("save(folder/'device_qualification.json',T.qualify(ctx,initial,ss,dev))", 'pass')
    original = original.replace('v.backward();', 'v.backward();capture_grad(model);')
    original = original.replace('if out.ndim==2:out=out[:,0]', 'if out.ndim==2:out=out[:,0]\n                    capture_out(out)')

    def run(fast, feedback, dropout, repeat):
        code = original
        if not feedback:
            code = code.replace("if policy=='PRIOR_LOOP':row[16]=(previous[i]-ctx.stats['ti_mu'])/ctx.stats['ti_sd'];row[17]=np.log1p(tm[j]-tm[0])", 'pass')
        if fast:
            code = P.transform(code)
            code = code.replace('if out.ndim==2:out=out[:,0]', 'if out.ndim==2:out=out[:,0]\n                    capture_out(out)')
        captured, outputs, gradients = {}, [], []
        def binary(path, value):
            if path.name == 'batch_resume.pt':
                captured.update(copy.deepcopy(value))
        def install(models, family):
            G.install_models(models, family)
            if not dropout:
                for m in models.values():
                    for layer in m.modules():
                        if isinstance(layer, O.torch.nn.Dropout):
                            layer.eval()
        ns = dict(vars(O))
        ns.update(pack=P.pack, install_models=install, GPU_CFG=G.GPU_CFG,
                  binary=binary, save=lambda *a, **kw: None, progress=lambda *a, **kw: None,
                  capture_out=(lambda out: outputs.append(out.detach().cpu().clone())) if repeat < 0 else (lambda out: None),
                  capture_grad=(lambda model: gradients.append({k: v.grad.detach().cpu().clone() for k, v in model.named_parameters() if v.grad is not None})) if repeat < 0 else (lambda model: None))
        exec(compile(code, '<discarded packed TRAIN qualification>', 'exec'), ns)
        O.torch.manual_seed(135)
        O.torch.cuda.manual_seed_all(135)
        O.torch.cuda.synchronize()
        started = time.perf_counter()
        ns['native'](small, O.UNITS[0], family, initial, dev)
        O.torch.cuda.synchronize()
        return captured, outputs, gradients, time.perf_counter() - started

    def compare(a, b, atol, rtol, where):
        if isinstance(a, O.torch.Tensor):
            assert O.torch.allclose(a.cpu(), b.cpu(), atol=atol, rtol=rtol), where
        elif isinstance(a, dict):
            assert a.keys() == b.keys(), where
            for k in a:
                compare(a[k], b[k], atol, rtol, where + '/' + str(k))
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b), where
            for k, (x, y) in enumerate(zip(a, b)):
                compare(x, y, atol, rtol, where + '/' + str(k))
        else:
            assert a == b, where

    details = []
    for feedback in (True, False):
        for dropout in (False, True):
            a = run(False, feedback, dropout, -1)
            b = run(True, feedback, dropout, -1)
            compare(a[1], b[1], 1e-4, 1e-4, 'outputs')
            compare(a[2], b[2], 2e-4, 2e-3, 'gradients')
            compare(a[0]['models'], b[0]['models'], 3e-5, 1e-4, 'models')
            compare(a[0]['optimizers'], b[0]['optimizers'], 3e-5, 1e-4, 'AdamW')
            for k in ('counts', 'updates', 'cpu_rng', 'cuda_rng'):
                compare(a[0][k], b[0][k], 0, 0, k)
            details.append({'feedback': feedback, 'dropout': dropout, 'original_seconds': a[3], 'packed_seconds': b[3]})
    # Capture overhead is equal in both variants. Repeated matched timing is a
    # conservative engineering selection; no speed is inferred from utilization.
    timings = [run(fast, True, True, i)[3] for i in range(3) for fast in (False, True)]
    original_seconds = statistics.median(timings[::2])
    packed_seconds = statistics.median(timings[1::2])
    result = {'all_pass': True, 'actual_TRAIN_segments': 16, 'steps': 64,
              'details': details, 'original_median_seconds': original_seconds,
              'packed_median_seconds': packed_seconds, 'speed_ratio': original_seconds / packed_seconds,
              'use_packed': packed_seconds < original_seconds * .95,
              'checks': ['outputs', 'per-TBPTT gradients', 'paired AdamW states', 'counts/updates', 'CPU/CUDA RNG', 'dropout off/on', 'feedback off/on'],
              'limits': 'Discarded TRAIN engineering probe; not long-trajectory identity or real-time inference latency.'}
    O.save(G.WORK / ('packed_qualification_' + family + '_' + key[0][:12] + '.json'), result)
    G.PACKED_QUALIFIED[key] = result
    return result


def worker(batch):
    sys.path.insert(0, str(HERE.parent / 'gpu_transition'))
    import runtime_gpu as G
    G.PACKED_BASE_GPU_SOURCE = G.gpu_source
    G.PACKED_QUALIFIED = {}
    base_sources = G.sources
    def sources():
        result = base_sources()
        paths = [*HERE.glob('*.py'), HERE.parent/'gpu_author_resume/step_resume.py',
                 HERE.parent/'PREREGISTRATION_B135_ADDENDUM7.md',
                 *[HERE.parent / name for name in ('PREREGISTRATION_B135_ADDENDUM8.md', 'PREREGISTRATION_B136_ADDENDUM2.md', 'PREREGISTRATION_B137_ADDENDUM2.md')]]
        for p in paths:
            rel = p.relative_to(ROOT).as_posix()
            old = subprocess.check_output(['git', 'show', 'HEAD:' + rel], cwd=ROOT)
            assert old.replace(b'\r\n', b'\n') == p.read_bytes().replace(b'\r\n', b'\n')
            result[rel] = G.O.sha(p)
        return result
    G.sources = sources
    G.O.pack = P.pack
    # Qualifier locks a per-unit/family implementation choice from discarded TRAIN.
    # A slow or mismatching candidate is never used for scientific updates.
    def gpu_source(code):
        code = G.PACKED_BASE_GPU_SOURCE(code)
        candidate = P.transform(code)
        return (code.replace('def native(', 'def _original_native(', 1) + '\n' +
                candidate.replace('def native(', 'def _packed_native(', 1) + '''
def native(ctx,unit,family,initial,dev):
    proof=T.qualify(ctx,initial,ctx.prepared['train']['D10'],dev)
    selected=_packed_native if proof['packed']['use_packed'] else _original_native
    return selected(ctx,unit,family,initial,dev)
''')
    G.gpu_source = gpu_source
    # S.worker replaces T.qualify itself; install our additional gate immediately
    # before its run_b135/main entry, after all prior source and restore guards.
    base_run = G.run_b135
    base_main = G.main
    def gate_install():
        old = G.O.T.qualify
        def gate(ctx, initial, segments, dev):
            family = 'TCN' if hasattr(initial, 'blocks') else 'LSTM'
            key = (ctx.prepared['artifact_sha256'], family)
            if key in G.PACKED_QUALIFIED:
                return {'all_pass': True, 'device': str(dev), 'packed': G.PACKED_QUALIFIED[key]}
            prior = old(ctx, initial, segments, dev)
            try:
                q = qualify(ctx, initial, segments, dev, G)
            except (AssertionError, RuntimeError) as exc:
                q = {'all_pass': False, 'use_packed': False, 'reason': str(exc)}
                G.O.save(G.WORK / ('packed_rejected_' + family + '_' + key[0][:12] + '.json'), q)
                G.PACKED_QUALIFIED[key] = q
            return {**prior, 'packed': q}
        G.O.T.qualify = gate
    def run():
        gate_install()
        return base_run()
    def main():
        gate_install()
        return base_main()
    G.run_b135 = run
    G.main = main
    BASE_WORKER(batch)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--attempt', required=True)
    p.add_argument('--batch', choices=('B135', 'B136', 'B137'))
    a = p.parse_args()
    assert a.attempt.isdigit()
    S.A.ATTEMPT = a.attempt
    S.A.QUEUE = ROOT / 'data/.gpu_research_queue' / ('author_resume' + a.attempt)
    S.A.worker = worker
    S.A.__file__ = str(Path(__file__))
    awake = ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        worker(a.batch) if a.batch else S.A.queue()
    except BaseException as exc:
        S.A.status('failed', error=str(exc), traceback=S.A.traceback.format_exc())
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
