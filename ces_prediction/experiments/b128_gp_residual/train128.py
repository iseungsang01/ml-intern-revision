"""B128 part (b): qualification and one production fit of the GP-anchored residual LSTM per validation design.

`--qualify` runs the zero-update initialization qualification; `--unit U` runs one registered fit (no retry, no resume)
and exports the selected-checkpoint VAL predictions. TRAIN and VAL only; TEST is never constructed or scored.
Registration: ces_prediction/experiments/PREREGISTRATION_B128.md sections 3 to 6.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common128 as C

import torch
from torch import nn
import data116 as D
import train116 as T
import data128 as A
import models128 as M

BATCH_SIZE = 16
QUALIFY_UNIT, QUALIFY_RULE, QUALIFY_ROWS = 'V1_r2_k0', 'D10', 64
BEAT_SECONDS = 20
LR, CLIP, PATIENCE, FACTOR, MIN_LR = 1e-3, 1.0, 3, 0.5, 1e-5
SMOKE_WEIGHTS = C.ROOT / 'data/.b117_focused/smoke/weights.npz'
HEAD_KEYS = ('model.readout.3.weight', 'model.readout.3.bias')


def fit_dir(unit):
    return C.OUT / 'fits' / unit


def atomic_checkpoint(folder, value):
    path = folder / 'latest.pt'
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def configure():
    env = C.configure_env()
    return T.configure('cuda'), env


def diagnostic_branch(sources):
    """Hash-bound branch of registration section 3, recomputed from the complete diagnostic."""
    data_copy, paper_copy = C.OUT / 'diagnostic.json', C.ROOT / 'docs/paper/b128_diagnostic.json'
    assert data_copy.is_file() and paper_copy.is_file(), 'Complete B128 diagnostic required before any fit'
    digest = C.sha(data_copy)
    assert digest == C.sha(paper_copy), 'Diagnostic copies differ'
    z = C.read(data_copy)
    assert z['batch'] == 'B128' and z['part'] == 'a' and not z['TEST_accessed'] and z['fits'] == 0
    for rel, value in z['sources'].items():
        if rel.endswith('.py'):
            assert sources.get(rel) == value, 'Source changed after the diagnostic: ' + rel
    m = z['seven_rule_means']['B117_direct_lstm']['V1_r2_k0']
    g = m['train_seven_rule_mean_eV2'] / m['val_seven_rule_mean_eV2']
    assert math.isclose(g, z['G_direct'], rel_tol=1e-12), 'G_direct does not follow from the diagnostic means'
    branch = C.branch_from_ratio(g)
    assert branch == z['branch'], 'Recorded branch differs from the registered rule'
    return {'diagnostic_sha256': digest, 'G_direct': g, 'branch': branch, **C.BRANCHES[branch]}


def normalized(values_eV, stats):
    return (np.asarray(values_eV, dtype=np.float64) - float(stats['ti_mu'])) / float(stats['ti_sd'])


def anchored_batches(segments, anchors_eV, stats, shuffle_seed=None):
    """data116.batches with the per-row causal GP anchor attached in the same segment order."""
    assert len(segments) == len(anchors_eV)
    order = list(range(len(segments)))
    if shuffle_seed is not None:
        random.Random(int(shuffle_seed)).shuffle(order)
    produced = 0
    for start, batch in zip(range(0, len(order), BATCH_SIZE),
                            D.batches(segments, 'cpu', batch_size=BATCH_SIZE, shuffle_seed=shuffle_seed)):
        chosen = order[start:start + BATCH_SIZE]
        assert batch['fidx'] == [int(segments[i]['fidx']) for i in chosen], 'Batch order drift'
        assert batch['segment'] == [int(segments[i]['segment']) for i in chosen], 'Batch order drift'
        raw = np.full(tuple(batch['y'].shape), np.nan, dtype=np.float64)
        for j, i in enumerate(chosen):
            values = np.asarray(anchors_eV[i], dtype=np.float64)
            assert len(values) == len(segments[i]['gi']), 'Anchor length differs from its segment'
            raw[j, :len(values)] = values
        finite = np.isfinite(raw)
        anchor = np.where(finite, normalized(np.where(finite, raw, 0.0), stats), 0.0)
        batch['anchor'] = torch.from_numpy(anchor.astype(np.float32))
        batch['anchor_finite'] = torch.from_numpy(finite)
        batch['anchor_eV'] = raw
        produced += 1
        yield batch
    assert produced == math.ceil(len(segments) / BATCH_SIZE), 'Incomplete batch sequence'


def segment_anchors(anchors, split, rule, segments):
    return [anchors[A.anchor_key(split, rule, s['fidx'], s['segment'])] for s in segments]


def validation_batches(prepared, unit, anchors):
    stats, result, counts = prepared['identity']['stats'], {}, {}
    for rule in C.TRAIN_RULES:
        support = D.common_row_support(unit, rule, split='val')
        wanted = np.asarray(support['idx'], dtype=np.int64)
        truth = {int(i): float(y) for i, y in zip(wanted, support['truth'])}
        segments = prepared['val'][rule]
        batches, found = [], []
        for batch in anchored_batches(segments, segment_anchors(anchors, 'val', rule, segments), stats):
            anon = np.asarray(D.anonymous_indices(batch['gi'].numpy()), dtype=np.int64)
            mask = batch['mask'].numpy() & np.isin(anon, wanted)
            assert batch['anchor_finite'].numpy()[mask].all(), 'Common VAL support row without finite anchor: ' + rule
            batch['score_mask'] = torch.as_tensor(mask)
            batch['score_truth'] = torch.tensor([truth[int(i)] for i in anon[mask]], dtype=torch.float64)
            found.extend(anon[mask].tolist())
            batches.append(batch)
        assert np.array_equal(np.sort(found), np.sort(wanted)), 'VAL support mismatch: ' + unit + '/' + rule
        result[rule] = batches
        counts[rule] = int(len(wanted))
    return result, counts


@torch.no_grad()
def validate(model, batches, stats, device, deadline):
    model.eval()
    mu, sd = float(stats['ti_mu']), float(stats['ti_sd'])
    total, count = 0.0, 0
    for batch in batches:
        if time.monotonic() >= deadline:
            return None
        x, anchor = batch['x'].to(device), batch['anchor'].to(device)
        prediction = model(x, anchor, batch['lengths'])
        mask = batch['score_mask'].to(device)
        error = prediction[mask].double() * sd + mu - batch['score_truth'].to(device)
        total += float((error * error).sum().item())
        count += int(mask.sum().item())
    assert count > 0 and np.isfinite(total)
    return {'sse': total, 'count': count, 'mse': total / count}


@torch.no_grad()
def predict_support(model, segments, anchors_eV, support, stats, device):
    model.eval()
    wanted = np.asarray(support['idx'], dtype=np.int64)
    ids, values, raw = [], [], []
    for batch in anchored_batches(segments, anchors_eV, stats):
        prediction = model(batch['x'].to(device), batch['anchor'].to(device), batch['lengths']).cpu().numpy()
        anon = np.asarray(D.anonymous_indices(batch['gi'].numpy()), dtype=np.int64)
        keep = batch['mask'].numpy() & np.isin(anon, wanted)
        assert batch['anchor_finite'].numpy()[keep].all(), 'Support row without finite anchor'
        ids.extend(anon[keep].tolist())
        values.extend(prediction[keep].astype(np.float64).tolist())
        raw.extend(batch['anchor_eV'][keep].tolist())
    ids, values, raw = np.asarray(ids, dtype=np.int64), np.asarray(values), np.asarray(raw)
    order = np.argsort(ids)
    assert np.array_equal(ids[order], np.sort(wanted)), 'Missing/duplicate prediction support'
    pos = np.searchsorted(ids[order], wanted)
    physical = values[order][pos] * float(stats['ti_sd']) + float(stats['ti_mu'])
    assert np.isfinite(physical).all()
    return physical, raw[order][pos]


def initialization_check(model):
    initialized = T.state_arrays(model)
    original = C.npz(SMOKE_WEIGHTS)
    assert set(initialized) == set(original), 'Parameter names differ from the seeded B116 core'
    for key, value in initialized.items():
        if key in HEAD_KEYS:
            assert np.count_nonzero(value) == 0, 'Head not zero: ' + key
        else:
            assert np.array_equal(value, original[key]), 'Seeded core differs: ' + key
    return initialized


def qualify():
    sources = C.source_guard()
    device, env = configure()
    branch = diagnostic_branch(sources)
    folder = C.OUT / 'qualify'
    assert not folder.exists() and not (C.OUT / 'qualify.json').exists(), 'No qualification retries'
    folder.mkdir(parents=True)
    C.progress('qualify_start', unit=QUALIFY_UNIT, rule=QUALIFY_RULE, branch=branch['branch'])
    prepared = D.load_prepared(QUALIFY_UNIT)
    stats = prepared['identity']['stats']
    anchors, receipt = A.anchors(QUALIFY_UNIT)
    candidates, candidate_anchors = [], []
    for s in prepared['train'][QUALIFY_RULE]:
        a = anchors[A.anchor_key('train', QUALIFY_RULE, s['fidx'], s['segment'])]
        if (np.asarray(s['mask'])[:QUALIFY_ROWS, 0] & np.isfinite(a[:QUALIFY_ROWS])).any():
            candidates.append({k: v[:QUALIFY_ROWS].copy() if isinstance(v, np.ndarray) and v.ndim else v
                               for k, v in s.items()})
            candidate_anchors.append(a[:QUALIFY_ROWS].copy())
        if len(candidates) == 2:
            break
    assert len(candidates) == 2, 'Need two real TRAIN segments with an F label and finite anchor in the first 64 rows'
    batch = next(anchored_batches(candidates, candidate_anchors, stats))
    x, anchor = batch['x'].to(device), batch['anchor'].to(device)
    model = M.make_model(C.SEED, branch['dropout']).to(device).eval()
    initialized = initialization_check(model)
    with torch.no_grad():
        prediction = model(x, anchor, batch['lengths'])
        assert torch.equal(prediction, anchor), 'Initialized output differs from the anchor'
        hidden = model.recurrent(x)[0]
        state, steps, step_hidden = None, [], []
        for t in range(x.shape[1]):
            value, state = model.forward_step(x[:, t], anchor[:, t], state)
            steps.append(value)
            step_hidden.append(state[0][0])
        step_error = float((torch.stack(steps, 1) - prediction).abs().max().item())
        step_hidden_error = float((torch.stack(step_hidden, 1) - hidden).abs().max().item())
        assert step_error <= 2e-5 and step_hidden_error <= 2e-5, 'Full/step mismatch'
        k = min(8, x.shape[1])
        prefix_error = float((model.recurrent(x[:, :k])[0] - hidden[:, :k]).abs().max().item())
        assert torch.equal(model(x[:, :k], anchor[:, :k]), prediction[:, :k]) and prefix_error <= 2e-5, 'Noncausal prefix'
        changed, changed_anchor = x.clone(), anchor.clone()
        changed[:, k:] = torch.flip(changed[:, k:], [1])
        changed_anchor[:, k:] = torch.flip(changed_anchor[:, k:], [1]) + 1.0
        future_error = float((model.recurrent(changed)[0][:, :k] - hidden[:, :k]).abs().max().item())
        assert torch.equal(model(changed, changed_anchor)[:, :k], prediction[:, :k]) and future_error <= 2e-5, \
            'Future rows changed earlier outputs'
    model.train()
    model.zero_grad(set_to_none=True)
    mask = batch['mask'].to(device) & batch['anchor_finite'].to(device)
    assert bool(mask.any())
    loss = (model(x, anchor, batch['lengths'])[mask] - batch['y'].to(device)[mask]).square().mean()
    assert torch.isfinite(loss).item()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters()), 'Nonfinite gradient'
    after = T.state_arrays(model)
    assert all(np.array_equal(initialized[k], after[k]) for k in initialized), 'Weights changed without optimizer'
    C.atomic_npz(folder / 'weights.npz', initialized)
    C.atomic_npz(folder / 'prefix.npz', {'x': batch['x'].numpy(), 'anchor': batch['anchor'].numpy(),
        'anchor_eV': batch['anchor_eV'], 'pred': prediction.cpu().numpy(), 'gi': batch['gi'].numpy(),
        'fidx': np.asarray(batch['fidx']), 'segment': np.asarray(batch['segment']), 'mask': batch['mask'].numpy(),
        'lengths': batch['lengths'].numpy()})
    assert C.same_code(C.source_guard(), sources)
    record = {'all_pass': True, 'sources': sources, 'env': env, **branch, 'unit': QUALIFY_UNIT, 'rule': QUALIFY_RULE,
              'rows': QUALIFY_ROWS, 'segments': 2, 'finite_anchor_rows': int(batch['anchor_finite'].sum().item()),
              'loss_rows': int(mask.sum().item()), 'initial_output_exact_anchor': True,
              'nonhead_seeded_core_identical': True, 'head_zero': True, 'step_max_abs': step_error,
              'step_hidden_max_abs': step_hidden_error, 'prefix_hidden_max_abs': prefix_error,
              'future_hidden_max_abs': future_error, 'prefix_causal': True, 'future_causal': True,
              'backward_finite': True, 'optimizer_updates': 0, 'TEST_accessed': False,
              'anchor_receipt_sha256': receipt['sha256'], 'smoke_weights_sha256': C.sha(SMOKE_WEIGHTS),
              'files': {p: C.sha(C.OUT / p) for p in ('qualify/weights.npz', 'qualify/prefix.npz')}}
    C.save(C.OUT / 'qualify.json', record)
    C.progress('qualify_complete', all_pass=True, step_max_abs=step_error, prefix_hidden_max_abs=prefix_error)


def fit(unit, wall_end, launch):
    assert unit in C.UNITS
    sources = C.source_guard()
    device, env = configure()
    branch = diagnostic_branch(sources)
    qualified = C.read(C.OUT / 'qualify.json')
    assert qualified['all_pass'] and C.same_code(qualified['sources'], sources), \
        'Qualification missing or from other code'
    assert qualified['diagnostic_sha256'] == branch['diagnostic_sha256'] and qualified['branch'] == branch['branch']
    folder = fit_dir(unit)
    assert not folder.exists(), 'One production fit per design; no automatic recovery or retry'
    folder.mkdir(parents=True)
    k = C.UNITS.index(unit) + 1
    fit_label = str(k) + '/' + str(len(C.UNITS))
    prepared = D.load_prepared(unit)
    stats = prepared['identity']['stats']
    mu, sd = float(stats['ti_mu']), float(stats['ti_sd'])
    anchors, anchor_receipt = A.anchors(unit)
    C.progress('preparing_validation', unit=unit, fit=fit_label)
    val_batches, val_counts = validation_batches(prepared, unit, anchors)
    rule_of = {id(s): r for r in C.TRAIN_RULES for s in prepared['train'][r]}
    model = M.make_model(C.SEED, branch['dropout']).to(device)
    initialization_check(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=branch['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=PATIENCE, factor=FACTOR, min_lr=MIN_LR)
    start = time.monotonic()
    budget = min(float(C.FIT_SECONDS), max(0.0, wall_end - time.time()))
    deadline = start + budget
    history, best, best_epoch, best_state = [], float('inf'), None, None
    total_updates, partial_updates, epoch_seconds = 0, 0, 0.0
    converged, reason, counters = False, 'max_epochs_safety', None
    C.save(folder / 'started.json', {'sources': sources, 'env': env, **branch, 'unit': unit, 'seed': C.SEED,
        'utc': T.utc(), 'budget_seconds': budget, 'fit_cap_seconds': C.FIT_SECONDS, 'wall_end_unix': wall_end,
        'min_epochs': C.MIN_EPOCHS, 'max_epochs': C.MAX_EPOCHS, 'anchor_receipt_sha256': anchor_receipt['sha256'],
        'val_support_rows': val_counts, 'TEST_accessed': False})

    def report(phase, **fields):
        now = time.monotonic()
        C.progress(phase, unit=unit, fit=fit_label, branch=branch['branch'], fit_elapsed_s=now - start,
                   overall_elapsed_s=time.time() - launch, best_val_mse=best if best_epoch else None,
                   best_epoch=best_epoch, lr=float(optimizer.param_groups[0]['lr']),
                   **C.epoch_etas(len(history), epoch_seconds, now - start, budget), **fields)

    for epoch in range(1, C.MAX_EPOCHS + 1):
        if time.monotonic() >= deadline:
            reason = 'wall_safety'
            break
        epoch_start = time.monotonic()
        segments, assignment_sha = T.epoch_segments(prepared, unit, C.SEED, epoch)
        rules = [rule_of[id(s)] for s in segments]
        seg_anchor = [anchors[A.anchor_key('train', r, s['fidx'], s['segment'])] for s, r in zip(segments, rules)]
        nb = math.ceil(len(segments) / BATCH_SIZE)
        rows_total = int(sum(len(s['gi']) for s in segments))
        model.train()
        updates, sse, count, rows_done, excluded = 0, 0.0, 0, 0, 0
        beat, interrupted = time.monotonic(), False
        for b, batch in enumerate(anchored_batches(segments, seg_anchor, stats, shuffle_seed=C.SEED * 1000 + epoch), 1):
            if time.monotonic() >= deadline:
                interrupted = True
                break
            x, y, label = T.to_device(batch, device)
            finite = batch['anchor_finite'].to(device)
            mask = label & finite
            excluded += int((label & ~finite).sum().item())
            rows_done += int(batch['lengths'].sum().item())
            if bool(mask.any()):
                optimizer.zero_grad(set_to_none=True)
                prediction = model(x, batch['anchor'].to(device), batch['lengths'])
                error = prediction[mask] - y[mask]
                loss = error.square().mean()
                assert torch.isfinite(loss).item(), 'Nonfinite TRAIN loss'
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                total_updates += 1
                sse += float(error.detach().double().square().sum().item())
                count += int(mask.sum().item())
            if time.monotonic() - beat >= BEAT_SECONDS:
                elapsed_epoch = time.monotonic() - epoch_start
                report('training', epoch=epoch, batch=str(b) + '/' + str(nb), rows=str(rows_done) + '/' + str(rows_total),
                       running_train_mse_eV2=sse / count * sd * sd if count else None,
                       epoch_eta_s=C.eta_seconds(rows_done, rows_total, elapsed_epoch))
                beat = time.monotonic()
        if interrupted:
            partial_updates, reason = updates, 'wall_safety_incomplete_epoch'
            break
        assert count > 0, 'Epoch without loss rows'
        metrics = {}
        for rule in C.TRAIN_RULES:
            report('validation', epoch=epoch, rule=rule)
            values = validate(model, val_batches[rule], stats, device, deadline)
            if values is None:
                interrupted = True
                break
            metrics[rule] = values
        if interrupted:
            partial_updates, reason = updates, 'wall_safety_incomplete_validation'
            break
        score = float(np.mean([metrics[r]['mse'] for r in C.TRAIN_RULES]))
        lr_used = float(optimizer.param_groups[0]['lr'])
        scheduler.step(score)
        if score < best:
            best, best_epoch = score, epoch
            best_state = T.state_arrays(model)
            C.atomic_npz(folder / 'best.npz', best_state)
        epoch_seconds += time.monotonic() - epoch_start
        elapsed = time.monotonic() - start
        wall_hit = time.monotonic() >= deadline
        entry = {'epoch': epoch, 'train_normalized_sse': sse, 'train_count': count,
                 'train_normalized_mse': sse / count, 'train_physical_mse': sse / count * sd * sd,
                 'train_F_rows_without_anchor': excluded, 'updates': updates, 'assignment_sha256': assignment_sha,
                 'val': metrics, 'seven_rule_mean_mse': score, 'lr_used': lr_used,
                 'lr_next': float(optimizer.param_groups[0]['lr']), 'elapsed_seconds': elapsed,
                 'epoch_seconds': time.monotonic() - epoch_start, 'best_epoch': best_epoch}
        history.append(entry)
        counters = C.stop_counters([h['seven_rule_mean_mse'] for h in history], [h['lr_used'] for h in history])[-1]
        entry.update({key: counters[key] for key in ('significant_best', 'last_significant_epoch',
                                                     'low_lr_streak', 'epochs_since_significant')})
        # Registration section 4: the first complete epoch satisfying the rule gives CONVERGED, also when the
        # deadline passed during that epoch's validation.
        converged = counters['converged']
        C.save(folder / 'history.json', history)
        atomic_checkpoint(folder, {'epoch': epoch, 'next_epoch': epoch + 1, 'validated': True,
            'global_updates': total_updates, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'rng_cpu': torch.get_rng_state(),
            'rng_cuda': torch.cuda.get_rng_state_all(), 'rng_numpy': np.random.get_state(),
            'rng_python': random.getstate(), 'best_epoch': best_epoch, 'best_val_mse': best,
            'counters': counters, 'sources': sources, 'branch': branch, 'env': env,
            'history_sha256': C.sha(folder / 'history.json'), 'history': list(history),
            'best_model_state': best_state, 'epoch_seconds_total': epoch_seconds})
        C.save(folder / 'recovery.json', {'epoch': epoch, 'validated': True,
            'latest_sha256': C.sha(folder / 'latest.pt'), 'best_sha256': C.sha(folder / 'best.npz'),
            'history_sha256': C.sha(folder / 'history.json'), 'sources': sources})
        report('epoch_complete', epoch=epoch, train_mse_eV2=entry['train_physical_mse'],
               val_mse_eV2=score, val_by_rule_eV2={r: metrics[r]['mse'] for r in C.TRAIN_RULES},
               lr_used=lr_used, low_lr_streak=counters['low_lr_streak'],
               epochs_since_significant=counters['epochs_since_significant'], converged=converged)
        if converged:
            reason = 'registered_statistical_stop'
            break
        if wall_hit:
            reason = 'wall_safety_after_complete_validation'
            break
    status = 'CONVERGED' if converged else 'SAFETY_CAPPED_NOT_CONVERGED'
    params = {'status': status, 'converged': converged, 'stop_reason': reason, 'unit': unit, 'seed': C.SEED,
        'sources': sources, 'env': env, **branch, 'completed_epochs': len(history), 'best_epoch': best_epoch,
        'best_val_mse': best if history else None, 'total_updates': total_updates,
        'discarded_partial_updates': partial_updates, 'actual_seconds': time.monotonic() - start,
        'budget_seconds': budget, 'fit_cap_seconds': C.FIT_SECONDS, 'min_epochs': C.MIN_EPOCHS,
        'max_epochs': C.MAX_EPOCHS, 'batch_size': BATCH_SIZE,
        'optimizer': {'name': 'AdamW', 'lr': LR, 'weight_decay': branch['weight_decay'], 'clip_grad_norm': CLIP},
        'scheduler': {'name': 'ReduceLROnPlateau', 'patience': PATIENCE, 'factor': FACTOR, 'min_lr': MIN_LR},
        'dropout': branch['dropout'], 'objective': 'masked_normalized_MSE_on_F_rows_with_finite_anchor',
        'selection': 'earliest_strict_minimum_common_support_seven_rule_physical_VAL_MSE',
        'prepared_artifact_sha256': prepared['artifact_sha256'], 'anchor_receipt_sha256': anchor_receipt['sha256'],
        'val_support_rows': val_counts, 'TEST_accessed': False,
        'runtime': {'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                    'device': torch.cuda.get_device_name(device)},
        'files': {p.name: C.sha(p) for p in folder.iterdir() if p.is_file()}}
    C.save(folder / 'params.json', params)
    files = {p.relative_to(C.OUT).as_posix(): C.sha(p) for p in folder.iterdir() if p.is_file()}
    if best_state is not None:
        weights = C.npz(folder / 'best.npz')
        model.load_state_dict({key.removeprefix('model.'): torch.as_tensor(v, device=device) for key, v in weights.items()})
        model.eval()
        for rule in C.TRAIN_RULES:
            report('export_best_validation', rule=rule, epoch=best_epoch)
            support = D.common_row_support(unit, rule, 'val')
            segments = prepared['val'][rule]
            prediction, anchor_eV = predict_support(model, segments, segment_anchors(anchors, 'val', rule, segments),
                                                    support, stats, device)
            path = C.OUT / 'val' / (unit + '_' + rule + '.npz')
            assert not path.exists()
            C.atomic_npz(path, {**support, 'prediction': prediction, 'anchor_eV': anchor_eV})
            files[path.relative_to(C.OUT).as_posix()] = C.sha(path)
            exported = float(np.mean((prediction - support['truth']) ** 2))
            assert np.isclose(exported, history[best_epoch - 1]['val'][rule]['mse'], rtol=1e-6), \
                'Exported VAL MSE differs from the selected epoch: ' + rule
    assert C.same_code(C.source_guard(), sources)
    C.save(C.OUT / ('fit_complete_' + unit + '.json'), {'all_pass': best_state is not None, 'unit': unit,
        'status': status, 'converged': converged, 'sources': sources, 'params_sha256': C.sha(folder / 'params.json'),
        'diagnostic_sha256': branch['diagnostic_sha256'], 'branch': branch['branch'], 'production_fits': 1,
        'TEST_accessed': False, 'files': files})
    report('fit_finished', status=status, completed_epochs=len(history), stop_reason=reason)
    assert best_state is not None, 'No complete TRAIN+VAL epoch; no retry'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--qualify', action='store_true')
    mode.add_argument('--unit', choices=C.UNITS)
    parser.add_argument('--wall-end', type=float, default=float('inf'), help='unix time of the GPU wall cap')
    parser.add_argument('--launch', type=float, default=None, help='unix time the queue launched')
    args = parser.parse_args()
    C.OUT.mkdir(parents=True, exist_ok=True)
    if args.qualify:
        qualify()
    else:
        fit(args.unit, args.wall_end, args.launch if args.launch is not None else time.time())
