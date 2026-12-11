"""Train the initial detector on the first task: real training set + one fake domain.

Every continual method starts from this detector; CFD-RR reuses its backbone as
the frozen feature extractor (Sec. 4). Only the train part of the benchmark split
is used for training, and the epoch with the best validation accuracy is kept
(the last epoch if the benchmark has no validation part). The continual test
images are never seen.

Example:
    python pretrain.py --domain sg1 --data_root /path/to/HQFD
    # -> checkpoints/hqfd_sg1_resnet50.pth  (the name used in configs/hqfd.yaml)
"""

import argparse
import copy
import os

import torch
import torch.nn.functional as F

from cfdrr.data import ImageListDataset, build_splits, load_benchmark
from cfdrr.models import load_detector
from train import set_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default='configs/hqfd.yaml')
    p.add_argument('--data_root', default=None)
    p.add_argument('--domain', required=True, help='Fake domain of the first task (e.g. sg1).')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3, help='SGD learning rate.')
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num_samples', type=int, default=None, help='Debug only.')
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output', default=None,
                   help='Output file. Default: checkpoints/<benchmark>_<domain>_resnet50.pth')
    return p.parse_args()


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        total += len(y)
    return correct / max(total, 1)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    bench = load_benchmark(args.config, args.data_root)
    if args.domain not in bench.domains:
        raise ValueError(f"unknown domain '{args.domain}', available: {sorted(bench.domains)}")

    real, fake = build_splits(bench, [args.domain], args.num_samples).values()
    train = ImageListDataset.real_fake(real['train'], fake['train'])
    val = ImageListDataset.real_fake(real['val'], fake['val']) if real['val'] else None
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == 'cuda')
    train_loader = torch.utils.data.DataLoader(train, shuffle=True, **kw)
    val_loader = torch.utils.data.DataLoader(val, shuffle=False, **kw) if val else None
    print(f"[pretrain] {bench.display(args.domain)}: {len(train)} train / "
          f"{len(val) if val else 0} val images")

    model = load_detector(None).to(device)       # ImageNet initialisation
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                          weight_decay=args.weight_decay)
    best_acc, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for b, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            if b % 200 == 0:
                print(f"  epoch {epoch} batch {b}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
        acc = accuracy(model, val_loader, device) if val_loader else float(epoch)
        if val_loader:
            print(f"[pretrain] epoch {epoch}/{args.epochs}  val acc {acc:.4f}", flush=True)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            best_state = copy.deepcopy(model.state_dict())

    out = args.output or os.path.join('checkpoints', f'{bench.name}_{args.domain}_resnet50.pth')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    torch.save({'state_dict': best_state, 'arch': 'resnet50', 'benchmark': bench.name,
                'domain': args.domain, 'epoch': best_epoch}, out)
    print(f"[pretrain] saved epoch {best_epoch} to {out}")


if __name__ == '__main__':
    main()
