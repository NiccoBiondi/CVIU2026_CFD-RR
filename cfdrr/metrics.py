"""Per-task detection metrics and continual-learning summaries (Sec. 5.2).

Matrices have T+1 rows and T columns:
  row 0      zero-shot evaluation, before any continual update (b_j)
  row i>=1   after training on task i
  column j   test domain of task j (real test pool + fakes of task j)
"""

import csv
import math

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

PER_TASK_METRICS = ('auc', 'balanced_accuracy', 'accuracy', 'real_recall', 'fake_recall')


def task_metrics(y_true, prob_fake, y_pred):
    """Metrics for one test domain. `prob_fake` is the score of the Fake class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    try:
        auc = float(roc_auc_score(y_true, prob_fake))
    except ValueError:              # a single class in y_true
        auc = math.nan
    return {
        'auc': auc,
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'accuracy': float(np.mean(y_true == y_pred)),
        'real_recall': float(np.mean(y_pred[y_true == 0] == 0)),
        'fake_recall': float(np.mean(y_pred[y_true == 1] == 1)),
    }


def continual_metrics(matrix):
    """C, BWT, FWT and next-domain score of a (T+1) x T matrix.

    C    = mean_j A[T, j]                          final average over all domains (Eq. 5)
    BWT  = mean_{j<T} (A[T, j] - A[j, j])          forgetting, <= 0 is worse (Eq. 6)
    FWT  = mean_{j>=2} (A[j-1, j] - b_j)           transfer vs. zero-shot b_j = A[0, j] (Eq. 7)
    NEXT = mean_{j>=2} A[j-1, j]                   score on the next domain before training on it
    (indices of A follow the paper: 1-based tasks, row 0 = zero-shot)
    """
    A = np.asarray(matrix, dtype=float)
    T = A.shape[1]
    assert A.shape[0] == T + 1, f"expected {T + 1} rows, got {A.shape[0]}"
    # A[i, j-1] in 0-based columns = performance on task j after training task i.
    c = float(np.nanmean(A[T, :]))
    if T < 2:
        return {'C': c, 'BWT': math.nan, 'FWT': math.nan, 'NEXT': math.nan}
    bwt = float(np.nanmean([A[T, j - 1] - A[j, j - 1] for j in range(1, T)]))
    nxt = [A[j - 1, j - 1] for j in range(2, T + 1)]
    fwt = float(np.nanmean([n - A[0, j - 1] for n, j in zip(nxt, range(2, T + 1))]))
    return {'C': c, 'BWT': bwt, 'FWT': fwt, 'NEXT': float(np.nanmean(nxt))}


def write_matrix(path, matrix, tasks):
    rows = ['zero_shot'] + [f'after_{t}' for t in tasks][:len(matrix) - 1]
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['train\\test'] + list(tasks))
        for name, row in zip(rows, matrix):
            w.writerow([name] + [f'{v:.6f}' for v in row])


def format_matrix(matrix, tasks, names=None):
    names = names or {}
    head = [names.get(t, t) for t in tasks]
    rows = ['zero-shot'] + head[:len(matrix) - 1]
    width = max(9, *(len(h) for h in head)) + 1
    lines = [' ' * width + ''.join(f'{h:>{width}}' for h in head)]
    for name, row in zip(rows, matrix):
        lines.append(f'{name:<{width}}' + ''.join(f'{v:>{width}.3f}' for v in row))
    return '\n'.join(lines)
