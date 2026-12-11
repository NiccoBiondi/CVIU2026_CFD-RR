"""Continual training loop shared by every method (protocol of Sec. 3 and 5)."""

import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import ImageListDataset, build_splits
from .metrics import PER_TASK_METRICS, continual_metrics, format_matrix, task_metrics, write_matrix


@torch.no_grad()
def score_dataset(method, dataset, device):
    """Fake probability and predicted label of every image of `dataset`."""
    probs, preds = [], []
    for x, _ in method.loader(dataset):
        logits = method.predict_logits(x.to(device, non_blocking=True)).float()
        probs.append(F.softmax(logits, dim=1)[:, 1].cpu())
        preds.append(logits.argmax(dim=1).cpu())
    return torch.cat(probs).numpy(), torch.cat(preds).numpy()


def evaluate(method, real_test, fake_tests, device):
    """One row of every metric matrix: each test domain = real test pool + its fakes.

    The real test pool is identical for all domains, so it is scored once.
    """
    p_real, y_real = score_dataset(method, real_test, device)
    results, raw = [], []
    for fake_test in fake_tests:
        p_fake, y_fake = score_dataset(method, fake_test, device)
        y_true = np.r_[np.zeros(len(p_real), int), np.ones(len(p_fake), int)]
        probs, preds = np.r_[p_real, p_fake], np.r_[y_real, y_fake]
        results.append(task_metrics(y_true, probs, preds))
        raw.append((y_true, probs))
    return results, raw


def train_one_task(method, task_id, train_set, args, device):
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=device.type == 'cuda', persistent_workers=args.num_workers > 0)
    n_batches = len(loader)
    for epoch in range(args.epochs):
        method.train_mode()
        seen, correct, loss_sum, t0 = 0, 0, 0.0, time.time()
        for b, (x, y) in enumerate(loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            method.optimizer.zero_grad(set_to_none=True)
            loss = method.training_loss(x, y, task_id)
            loss.backward()
            method.optimizer.step()
            seen += len(y)
            loss_sum += loss.item() * len(y)
            if b % args.log_every == 0 or b == n_batches:
                print(f"    epoch {epoch + 1}/{args.epochs}  batch {b}/{n_batches}  "
                      f"loss {loss_sum / seen:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    del loader


def run(method, bench, order, args, device, out_dir):
    tasks = order.tasks
    names = {t: bench.display(t) for t in tasks}
    splits = build_splits(bench, tasks, args.num_samples)
    real_train, real_test = splits['real']['train'], splits['real']['test']
    train_sets = [ImageListDataset.real_fake(real_train, splits[t]['train']) for t in tasks]
    real_test_set = ImageListDataset.real_fake(real_test, [])
    fake_test_sets = [ImageListDataset.real_fake([], splits[t]['test']) for t in tasks]

    print(f"[data] real: {len(real_train)} train / {len(real_test)} test")
    for t in tasks:
        print(f"[data] {names[t]:>8}: {len(splits[t]['train'])} train / {len(splits[t]['test'])} test")
    # Counts + checksums identify the split; the full test lists are written only
    # with --save_predictions, where they index final_predictions.npz.
    digest = {k: {f'n_{part}': len(v[part]) for part in ('train', 'test')}
              | {'test_sha1': hashlib.sha1('\n'.join(v['test']).encode()).hexdigest()}
              for k, v in splits.items()}
    with open(os.path.join(out_dir, 'split.json'), 'w') as f:
        json.dump(digest, f, indent=2)
    if args.save_predictions:
        with open(os.path.join(out_dir, 'test_images.json'), 'w') as f:
            json.dump({k: v['test'] for k, v in splits.items()}, f)

    matrices = {m: [] for m in PER_TASK_METRICS}

    def eval_and_log(stage):
        rows, raw = evaluate(method, real_test_set, fake_test_sets, device)
        for m in PER_TASK_METRICS:
            matrices[m].append([r[m] for r in rows])
        print(f"[eval] {stage}: " + "  ".join(
            f"{names[t]} auc={r['auc']:.3f} bacc={r['balanced_accuracy']:.3f}"
            for t, r in zip(tasks, rows)), flush=True)
        return raw

    print("\n=== zero-shot evaluation ===")
    eval_and_log('zero-shot')
    for t, task in enumerate(tasks):
        print(f"\n=== task {t + 1}/{len(tasks)}: {names[task]} ===")
        method.before_task(t, train_sets[t])
        train_one_task(method, t, train_sets[t], args, device)
        method.after_task(t, train_sets[t])
        raw = eval_and_log(f'after {names[task]}')

    # ---- outputs ----------------------------------------------------------
    summary = {}
    for m in PER_TASK_METRICS:
        write_matrix(os.path.join(out_dir, f'{m}_matrix.csv'), matrices[m], tasks)
        summary[m] = continual_metrics(matrices[m])
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump({'tasks': tasks, 'summary': summary, 'matrices': matrices}, f, indent=2)
    if args.save_predictions:
        np.savez_compressed(os.path.join(out_dir, 'final_predictions.npz'),
                            **{f'{t}_label': y for t, (y, _) in zip(tasks, raw)},
                            **{f'{t}_prob_fake': p for t, (_, p) in zip(tasks, raw)})
    if args.save_model:
        torch.save(method.state_dict(), os.path.join(out_dir, 'final_model.pth'))

    print("\n=== AUC matrix (rows: after training on, columns: test domain) ===")
    print(format_matrix(matrices['auc'], tasks, names))
    for key, label in (('auc', 'AUC'), ('balanced_accuracy', 'ACC')):
        s = summary[key]
        print(f"C-{label} {s['C']:.4f}   BWT-{label} {s['BWT']:+.4f}   "
              f"FWT-{label} {s['FWT']:+.4f}   next-domain {label} {s['NEXT']:.4f}")
    print(f"\nResults written to {out_dir}")
    return summary
