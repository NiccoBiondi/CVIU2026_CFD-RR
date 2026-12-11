"""Benchmark definition, fixed train/val/test splits and image datasets.

A benchmark is a YAML file (see configs/hqfd.yaml and docs/BENCHMARKS.md) that
lists one set of real folders, one folder per fake domain, the split rule and
the continual orders. Labels are Real = 0, Fake = 1 everywhere.
"""

import os
import random
from dataclasses import dataclass, field

import yaml
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tiff')
REAL, FAKE = 0, 1
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Order:
    name: str
    tasks: list
    checkpoint: str | None = None


@dataclass
class Benchmark:
    name: str
    root: str
    real: list                      # absolute folders with real images
    domains: dict                   # domain key -> absolute folder
    orders: dict                    # order name -> Order
    split_dirs: dict | None = None  # {'train': 'train_set', 'val': ..., 'test': ...} or None
    test_ratio: float = 0.2         # random split, used only when split_dirs is None
    split_seed: int = 0
    display_names: dict = field(default_factory=dict)

    def display(self, domain):
        return self.display_names.get(domain, domain)


def _resolve(path, base):
    path = os.path.expanduser(os.path.expandvars(path))
    return path if os.path.isabs(path) else os.path.join(base, path)


def load_benchmark(config_path, data_root=None):
    """Read a benchmark YAML. `data_root` overrides the `root` field."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    root = data_root or os.path.expandvars(str(cfg.get('root', '')))
    if not root or '$' in root:
        raise ValueError(
            f"Data root of '{cfg['name']}' is not set: pass --data_root or set the "
            f"environment variable used in {config_path} (root: {cfg.get('root')}).")
    root = os.path.expanduser(root)

    real = cfg['real'] if isinstance(cfg['real'], list) else [cfg['real']]
    split = cfg.get('split', {})
    orders = {}
    for name, o in cfg.get('orders', {}).items():
        ckpt = o.get('checkpoint')
        orders[name] = Order(name, list(o['tasks']),
                             _resolve(ckpt, REPO_ROOT) if ckpt else None)
        unknown = [t for t in o['tasks'] if t not in cfg['domains']]
        if unknown:
            raise ValueError(f"Order '{name}' uses unknown domains {unknown}.")

    return Benchmark(
        name=cfg['name'],
        root=root,
        real=[_resolve(r, root) for r in real],
        domains={k: _resolve(v, root) for k, v in cfg['domains'].items()},
        orders=orders,
        split_dirs={k: split[k] for k in ('train', 'val', 'test') if k in split} or None,
        test_ratio=float(split.get('test_ratio', 0.2)),
        split_seed=int(split.get('seed', 0)),
        display_names=cfg.get('display_names', {}) or {},
    )


def list_images(folders):
    """Sorted list of every image below `folders` (searched recursively)."""
    paths = []
    for folder in folders:
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Folder not found: {folder}")
        for dirpath, _, files in os.walk(folder):
            paths.extend(os.path.join(dirpath, f) for f in files
                         if f.lower().endswith(IMAGE_EXTENSIONS))
    if not paths:
        raise ValueError(f"No images found in {folders}")
    return sorted(paths)


def split_paths(paths, test_ratio, seed, key):
    """Random but deterministic train/test split, for datasets without split folders.
    `key` gives each domain its own permutation."""
    paths = list(paths)
    random.Random(f"{seed}-{key}").shuffle(paths)
    n_train = int(len(paths) / (1.0 + test_ratio))
    return paths[:n_train], paths[n_train:]


def build_splits(bench, domains, num_samples=None):
    """Train/val/test path lists for the real set and for each requested fake domain.

    Returns {'real': {'train': [...], 'val': [...], 'test': [...]}, <domain>: {...}}.
    With `split_dirs` (HQFD) the parts are the subfolders of every folder, e.g.
    <folder>/train_set and <folder>/test_set. Otherwise the folder is split at
    random with `test_ratio` / `seed` and 'val' is empty.

    `num_samples` (debugging only) keeps a random but fixed subset of N training
    and int(N * 0.2) val/test images per class, drawn from the same parts, so a
    reduced run never trains on a test image.
    """
    groups = {'real': bench.real}
    groups.update({d: [bench.domains[d]] for d in domains})
    splits = {}
    for key, folders in groups.items():
        if bench.split_dirs:
            parts = {part: list_images([os.path.join(f, sub) for f in folders])
                     for part, sub in bench.split_dirs.items()}
        else:
            train, test = split_paths(list_images(folders), bench.test_ratio, bench.split_seed, key)
            parts = {'train': train, 'test': test}
        parts.setdefault('val', [])
        if num_samples is not None:
            for part, paths in parts.items():
                n = num_samples if part == 'train' else int(num_samples * 0.2)
                if len(paths) < n:
                    raise ValueError(f"'{key}' has {len(paths)} {part} images, "
                                     f"--num_samples {num_samples} needs {n}.")
                paths = list(paths)
                random.Random(f"{bench.split_seed}-{key}-{part}").shuffle(paths)
                parts[part] = sorted(paths[:n])
        splits[key] = parts
    return splits


def default_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class ImageListDataset(Dataset):
    """(image, label) pairs from an explicit list of paths."""

    def __init__(self, paths, labels, transform=None):
        assert len(paths) == len(labels)
        self.paths = list(paths)
        self.targets = list(labels)
        self.transform = transform or default_transform()

    @classmethod
    def real_fake(cls, real_paths, fake_paths, transform=None):
        return cls(list(real_paths) + list(fake_paths),
                   [REAL] * len(real_paths) + [FAKE] * len(fake_paths), transform)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as img:
            x = self.transform(img.convert('RGB'))
        return x, self.targets[idx]
