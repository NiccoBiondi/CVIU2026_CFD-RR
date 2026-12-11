"""Run one continual-learning sequence.

Example (CFD-RR on the chronological order of HQFD):
    python train.py --method cfd_rr --order chronological --data_root /path/to/HQFD
"""

import argparse
import json
import os
import random

import numpy as np
import torch

from cfdrr.data import Order, load_benchmark
from cfdrr.methods import METHODS, build_method
from cfdrr.models import load_detector
from cfdrr.trainer import run


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default='configs/hqfd.yaml', help='Benchmark YAML.')
    p.add_argument('--data_root', default=None, help='Overrides `root` of the benchmark YAML.')
    p.add_argument('--order', default='chronological',
                   help='Order defined in the benchmark YAML (HQFD: chronological, gan_first, '
                        'diffusion_first, random).')
    p.add_argument('--tasks', nargs='+', default=None,
                   help='Custom order (domain keys). Overrides --order; needs --checkpoint.')
    p.add_argument('--checkpoint', default=None,
                   help='Initial detector. Default: the checkpoint of the order in the YAML.')
    p.add_argument('--method', default='cfd_rr', choices=sorted(METHODS))

    g = p.add_argument_group('optimisation (shared by all methods)')
    g.add_argument('--epochs', type=int, default=10, help='Epochs per task.')
    g.add_argument('--batch_size', type=int, default=64)
    g.add_argument('--lr', type=float, default=1e-3, help='Adam learning rate.')
    g.add_argument('--seed', type=int, default=0,
                   help='Run seed (initialisation, shuffling, anchor sampling). '
                        'The train/test split is fixed by the benchmark YAML.')

    g = p.add_argument_group('runtime')
    g.add_argument('--num_samples', type=int, default=None,
                   help='Debug only: N training images per class and per domain.')
    g.add_argument('--num_workers', type=int, default=8)
    g.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    g.add_argument('--output_dir', default='results')
    g.add_argument('--tag', default=None, help='Suffix of the result folder (e.g. anc5000).')
    g.add_argument('--log_every', type=int, default=200, help='Print every N batches.')
    g.add_argument('--save_predictions', action='store_true',
                   help='Save the final fake probabilities of every test image.')
    g.add_argument('--save_model', action='store_true', help='Save the final model/head.')

    for cls in METHODS.values():
        cls.add_args(p)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    bench = load_benchmark(args.config, args.data_root)
    if args.tasks:
        unknown = [t for t in args.tasks if t not in bench.domains]
        if unknown:
            raise ValueError(f"unknown domains {unknown}, available: {sorted(bench.domains)}")
        if args.checkpoint is None:
            raise ValueError("--tasks needs --checkpoint (a detector trained on the first task).")
        order = Order('custom-' + '_'.join(args.tasks), list(args.tasks), args.checkpoint)
    else:
        if args.order not in bench.orders:
            raise ValueError(f"unknown order '{args.order}', available: {sorted(bench.orders)}")
        order = bench.orders[args.order]
    checkpoint = args.checkpoint or order.checkpoint
    if checkpoint is None or not os.path.isfile(checkpoint):
        raise FileNotFoundError(
            f"Initial detector not found: {checkpoint}. Train it first: "
            f"python pretrain.py --domain {order.tasks[0]} (see README).")

    run_name = args.method + (f'_{args.tag}' if args.tag else '')
    out_dir = os.path.join(args.output_dir, bench.name, order.name, run_name, f'seed{args.seed}')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump({**vars(args), 'tasks': order.tasks, 'checkpoint': checkpoint}, f, indent=2)

    print(f"[run] {run_name} | {bench.name} / {order.name}: "
          f"{' -> '.join(bench.display(t) for t in order.tasks)} | device {device}")
    method = build_method(args.method, load_detector(checkpoint), args, device)
    method.optimizer = method.make_optimizer(args.lr)
    run(method, bench, order, args, device, out_dir)


if __name__ == '__main__':
    main()
