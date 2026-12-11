"""Build the HQFD folder layout from the original 1024x1024 datasets (see README.md).

Each source must provide at least 70,000 images. Images are ordered by the
number in their file name (FFHQ 00000.png, StyleGAN/StyleGAN2 000000.png,
StyleGAN3/StyleGAN-XL seed0000.png, SFHQ SFHQ_pt2_00000001.jpg) and the first
70,000 are split as in the paper:

    positions      0 - 49,999  -> train_set
    positions 50,000 - 59,999  -> val_set
    positions 60,000 - 69,999  -> test_set

Output:  <out>/<domain>/{train_set,val_set,test_set}/<file>

Example:
    python tools/prepare_hqfd.py --out /data/HQFD \\
        --real /data/ffhq/images1024x1024 \\
        --sg1 /data/stylegan_psi0.5 --sg2 /data/stylegan2_psi0.5 \\
        --sg3 /data/stylegan3_psi0.5 --sgxl /data/stylegan_xl_psi0.5 \\
        --sdv14 /data/sfhq_part2 --sdv21 /data/sfhq_part4

Sources can be given in separate calls.

--mode resize (default) re-encodes every image to --size x --size JPEG
(Lanczos, quality --jpeg_quality), i.e. 256x256 JPEG q95: this is the data the
paper's experiments were run on. --mode symlink / --mode copy keep the
original 1024x1024 files instead.
"""

import argparse
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tiff')
SPLITS = (('train_set', 0, 50_000), ('val_set', 50_000, 60_000), ('test_set', 60_000, 70_000))
DOMAINS = {
    'real':  'FFHQ images1024x1024 (real)',
    'sg1':   'StyleGAN FFHQ images released by NVlabs/stylegan, psi=0.5',
    'sg2':   'StyleGAN2 FFHQ images released by NVlabs/stylegan2, psi=0.5',
    'sg3':   'StyleGAN3 gen_images.py, FFHQ 1024x1024 model, psi=0.5, seeds 0-69,999',
    'sgxl':  'StyleGAN-XL gen_images.py, FFHQ 1024x1024 model, psi=0.5, seeds 0-69,999',
    'sdv14': 'SFHQ part 2 (Stable Diffusion v1.4)',
    'sdv21': 'SFHQ part 4 (Stable Diffusion v2.1)',
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True, help='HQFD root to create.')
    for key, desc in DOMAINS.items():
        p.add_argument(f'--{key}', default=None, metavar='DIR', help=desc)
    p.add_argument('--mode', choices=['resize', 'symlink', 'copy'], default='resize',
                   help='resize (default): 256x256 JPEG q95, as in the paper; '
                        'symlink / copy: keep the original 1024x1024 files.')
    p.add_argument('--size', type=int, default=256, help='Side length for --mode resize.')
    p.add_argument('--jpeg_quality', type=int, default=95, help='JPEG quality for --mode resize.')
    p.add_argument('--workers', type=int, default=os.cpu_count() or 8)
    return p.parse_args()


def ordered_images(folder):
    """The first 70,000 images of `folder`, sorted by the last number in the file name."""
    items = []
    for dirpath, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(IMAGE_EXTENSIONS):
                nums = re.findall(r'\d+', os.path.splitext(f)[0])
                if not nums:
                    sys.exit(f"[error] no number in file name: {os.path.join(dirpath, f)}")
                items.append((int(nums[-1]), os.path.join(dirpath, f)))
    items.sort()
    if len(items) < 70_000:
        sys.exit(f"[error] {folder} has {len(items)} images, 70,000 are needed.")
    idx = [i for i, _ in items[:70_000]]
    if len(set(idx)) != len(idx):
        sys.exit(f"[error] duplicate image numbers in {folder}.")
    return [path for _, path in items[:70_000]]


def place(job):
    src, dst, mode, size, quality = job
    if os.path.lexists(dst):
        return
    if mode == 'symlink':
        os.symlink(os.path.abspath(src), dst)
    elif mode == 'copy':
        shutil.copy2(src, dst)
    else:
        with Image.open(src) as im:
            im.convert('RGB').resize((size, size), Image.Resampling.LANCZOS).save(
                dst, format='JPEG', quality=quality)


def main():
    args = parse_args()
    sources = {k: getattr(args, k) for k in DOMAINS if getattr(args, k)}
    if not sources:
        sys.exit("[error] give at least one source, e.g. --real /path/to/ffhq/images1024x1024")
    for key, folder in sources.items():
        paths = ordered_images(folder)
        jobs = []
        for split, start, end in SPLITS:
            out_dir = os.path.join(args.out, key, split)
            os.makedirs(out_dir, exist_ok=True)
            for src in paths[start:end]:
                name = os.path.basename(src)
                if args.mode == 'resize':
                    name = os.path.splitext(name)[0] + '.jpg'
                jobs.append((src, os.path.join(out_dir, name), args.mode, args.size, args.jpeg_quality))
        print(f"[{key}] {DOMAINS[key]}: {os.path.basename(paths[0])} ... "
              f"{os.path.basename(paths[-1])} -> {os.path.join(args.out, key)} ({args.mode})", flush=True)
        if args.mode == 'resize':
            with ProcessPoolExecutor(args.workers) as ex:
                list(ex.map(place, jobs, chunksize=256))
        else:
            for job in jobs:
                place(job)
    print("[done]")


if __name__ == '__main__':
    main()
