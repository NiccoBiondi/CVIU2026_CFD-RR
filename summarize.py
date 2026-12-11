"""Collect results/ into the tables of the paper (Tab. 1: AUC, Tab. 2: balanced accuracy).

    python summarize.py                      # every run under results/
    python summarize.py --root results --metric auc
Runs with several seeds are reported as mean (and std when more than one seed).
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ORDER_SORT = ['chronological', 'gan_first', 'diffusion_first', 'random']
METHOD_SORT = ['finetune', 'icarl', 'cfd_rr']
LABELS = {'auc': 'AUC', 'balanced_accuracy': 'ACC'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='results')
    p.add_argument('--metric', choices=['auc', 'balanced_accuracy', 'both'], default='both')
    args = p.parse_args()

    runs = defaultdict(list)       # (benchmark, order, run_name) -> [summary, ...]
    for path in glob.glob(os.path.join(args.root, '*', '*', '*', 'seed*', 'metrics.json')):
        bench, order, name = path.split(os.sep)[-5:-2]
        with open(path) as f:
            runs[(bench, order, name)].append(json.load(f)['summary'])
    if not runs:
        print(f"No metrics.json found under {args.root}/")
        return

    def rank(seq, name):
        # run names are <method> or <method>_<tag>
        return next((i for i, s in enumerate(seq) if name == s or name.startswith(s + '_')), len(seq))

    metrics = ['auc', 'balanced_accuracy'] if args.metric == 'both' else [args.metric]
    for metric in metrics:
        lab = LABELS[metric]
        print(f"\n| Benchmark | Order | Method | seeds | C-{lab} | BWT-{lab} | FWT-{lab} | next-{lab} |")
        print("|---|---|---|---|---|---|---|---|")
        for key in sorted(runs, key=lambda k: (k[0], rank(ORDER_SORT, k[1]),
                                               rank(METHOD_SORT, k[2]), k[2])):
            vals = runs[key]
            cells = []
            for stat in ('C', 'BWT', 'FWT', 'NEXT'):
                xs = np.array([v[metric][stat] for v in vals], dtype=float)
                cell = f"{xs.mean():.3f}" + (f" ± {xs.std(ddof=1):.3f}" if len(xs) > 1 else "")
                cells.append(cell)
            print(f"| {key[0]} | {key[1]} | {key[2]} | {len(vals)} | " + " | ".join(cells) + " |")


if __name__ == '__main__':
    main()
