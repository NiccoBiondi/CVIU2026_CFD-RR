# Datasets, benchmarks and initial detectors

A **benchmark** is one YAML file in `configs/`. It says:

* where the real images are;
* where each fake domain is (one domain = one continual task);
* how each folder is split into train, validation and test;
* which continual **orders** exist, and which initial detector each order starts from.

No code changes are needed to add a dataset or an order.

## 1. Anatomy of a benchmark file

```yaml
name: hqfd                 # used in result paths: results/<name>/<order>/...
root: ${HQFD_ROOT}         # base folder; env variables are expanded; --data_root overrides it

real: real                 # one folder or a list of folders, relative to root

domains:                   # key -> folder (images are searched recursively)
  sg1:   sg1
  sdv14: sdv14
  # ...

display_names:             # optional, used in logs and tables
  sg1: SG
  sdv14: SDv1.4

split:                     # option A (HQFD): fixed subfolders inside every folder
  train: train_set
  val: val_set             # optional; used only by pretrain.py to pick the best epoch
  test: test_set
# split:                   # option B: no subfolders, random but fixed split
#   test_ratio: 0.2        # n_train = int(N / (1 + test_ratio)); the rest is test
#   seed: 0                # fixes the split, independently of the run seed

orders:
  chronological:
    tasks: [sg1, sg2, sdv14, sg3, sgxl, sdv21]
    checkpoint: checkpoints/hqfd_sg1_resnet50.pth   # relative to the repo root, or absolute
```

Image formats: `.png .jpg .jpeg .bmp .webp .tiff`. Labels are always **Real = 0, Fake = 1**.

## 2. How the data of a run is built

Following Sec. 3 of the paper (Eq. 1: T_t = T^r ∪ T^f_t):

1. Every folder (the real set and each fake domain) is split into train/val/test,
   either by its subfolders (option A) or by a seeded shuffle (option B, where each
   domain gets its own permutation and there is no validation part).
2. The **real training set is shared**: every step trains on *all* real training
   images plus the training fakes of the current domain only.
3. Test domain *j* is the **real test set** plus the test fakes of domain *j*. Every
   test domain is evaluated after every step, which fills one row of the matrix.

Because the split depends only on the YAML, `pretrain.py` and `train.py` see the
same partition. The initial detector never trains on a test image of the continual run.
`split.json` in each result folder records the image counts and a checksum of the test lists.

## 3. Adding a new order

Add an entry under `orders:`. Its `checkpoint` must be a detector trained on the
**first** task of the order:

```yaml
orders:
  my_order:
    tasks: [sdv21, sg3, sg1]
    checkpoint: checkpoints/hqfd_sdv21_resnet50.pth
```

```sh
python pretrain.py --domain sdv21                 # writes checkpoints/hqfd_sdv21_resnet50.pth
python train.py --method cfd_rr --order my_order
```

For a one-off experiment, skip the YAML:
`python train.py --tasks sdv21 sg3 sg1 --checkpoint path/to/detector.pth`.

## 4. Adding a new dataset

1. Arrange the images as one folder of real images plus one folder per fake source.
   Inside each, either create `train_set/`, `val_set/` and `test_set/` (option A), or
   leave the images unsplit (option B). Deeper subfolders are fine, because folders
   are searched recursively. `tools/prepare_hqfd.py` shows how HQFD is arranged.
2. Copy `configs/hqfd.yaml` to `configs/<name>.yaml` and edit `name`, `root`,
   `real`, `domains` and `orders`. If your real images come from several sources,
   list several folders under `real:`.
3. Train an initial detector on the first domain of each order:
   `python pretrain.py --config configs/<name>.yaml --domain <first_domain>`.
4. Run: `python train.py --config configs/<name>.yaml --order <order> --method cfd_rr`.

The split is decided in a single place, `build_splits` in `cfdrr/data.py`.

## 5. Initial detectors (models)

All methods share the detector of `cfdrr/models.py`: a torchvision ResNet-50 whose
`fc` layer outputs 2 logits. `features(x)` returns the 2048-d pooled embedding
phi(x), which CFD-RR uses for anchors and relative representations.

`pretrain.py` trains it from ImageNet weights on the real training set plus one fake
domain, with SGD (lr 1e-3, momentum 0.9, weight decay 1e-4), 10 epochs and batch 64.
It keeps the epoch with the best validation accuracy and saves `{'state_dict': ...}`
to `checkpoints/<benchmark>_<domain>_resnet50.pth`.
`load_detector` accepts this format or a bare state dict.

To use another backbone, write a class with the same two methods (`features`, `forward`)
and a `feature_dim` attribute, and return it from `load_detector`. The methods only
rely on that interface.

Images are resized to 224×224 and normalised with the ImageNet statistics, with no
augmentation (`default_transform` in `cfdrr/data.py`).
