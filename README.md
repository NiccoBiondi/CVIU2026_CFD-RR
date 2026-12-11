# CFD-RR: Continual Facial Deepfake Detection Using Relative Representations

Official code of the paper **"Continual Facial Deepfake Detection Using Relative Representations"**,
Computer Vision and Image Understanding, 2026.

**[Project page](https://niccobiondi.github.io/projects/cfd-rr/)**

New face generators keep appearing, and fine-tuning a deepfake detector on each one
makes it forget the previous ones. CFD-RR treats each generator as one step of a
**rehearsal-free dataset-incremental** sequence. It works as follows:

1. Freeze the backbone of a detector trained on the first generator.
2. Sample **K real faces** once, as fixed anchors.
3. Represent every image by its **cosine similarities to the anchors**, a vector r(x) in R^K.
4. Train only a **linear classifier** on r(x), carried over from step to step.

No fake image from a previous step is ever stored or replayed.

This repository contains:

| | |
|---|---|
| `cfd_rr` | the proposed method |
| `finetune` | *Baseline* of the paper: naive sequential fine-tuning |
| `icarl` | iCaRL, rehearsal-free (distillation + nearest-class-mean) |
| HQFD | the High-Quality Facial Deepfake benchmark, with the paper's **four orders** |

## 1. Installation

```sh
git clone https://github.com/NiccoBiondi/CVIU2026_CFD-RR.git && cd CVIU2026_CFD-RR
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # or your CUDA / ROCm build
pip install -r requirements.txt
```

The code is plain PyTorch. It runs on NVIDIA (CUDA) and AMD (ROCm) GPUs, and on CPU for debugging.

## 2. Data: building HQFD

HQFD pairs 70,000 real faces with 70,000 synthetic faces from each of six generators.
Download the **1024×1024** version of every source:

| Domain | Key | Source | Images used |
|---|---|---|---|
| Real (FFHQ) | `real` | [NVlabs/ffhq-dataset](https://github.com/NVlabs/ffhq-dataset), `images1024x1024` | all 70,000 |
| StyleGAN | `sg1` | [NVlabs/stylegan](https://github.com/NVlabs/stylegan): released FFHQ images, ψ = 0.5 | first 70,000 |
| StyleGAN2 | `sg2` | [NVlabs/stylegan2](https://github.com/NVlabs/stylegan2): released FFHQ images, ψ = 0.5 | first 70,000 |
| StyleGAN3 | `sg3` | [NVlabs/stylegan3](https://github.com/NVlabs/stylegan3): generated with the official `gen_images.py` and the pretrained FFHQ 1024×1024 model, ψ = 0.5 | seeds 0–69,999 |
| StyleGAN-XL | `sgxl` | [autonomousvision/stylegan-xl](https://github.com/autonomousvision/stylegan-xl): generated with the official `gen_images.py` and the pretrained FFHQ 1024×1024 model, ψ = 0.5 | seeds 0–69,999 |
| Stable Diffusion v1.4 | `sdv14` | [SFHQ part 2](https://www.kaggle.com/datasets/selfishgene/synthetic-faces-high-quality-sfhq-part-2) (Kaggle) | first 70,000 |
| Stable Diffusion v2.1 | `sdv21` | [SFHQ part 4](https://www.kaggle.com/datasets/selfishgene/synthetic-faces-high-quality-sfhq-part-4) (Kaggle) | first 70,000 |

For StyleGAN3 and StyleGAN-XL, run each repository's `gen_images.py` with its FFHQ 1024×1024
network, `--trunc=0.5` and `--seeds=0-69999`.

Then build the benchmark:

```sh
python tools/prepare_hqfd.py --out /path/to/HQFD \
    --real  /path/to/ffhq/images1024x1024 \
    --sg1   /path/to/stylegan_images   --sg2  /path/to/stylegan2_images \
    --sg3   /path/to/stylegan3_images  --sgxl /path/to/stylegan_xl_images \
    --sdv14 /path/to/sfhq_part2        --sdv21 /path/to/sfhq_part4
```

The script orders each source by the number in its file names and keeps the first 70,000 images.
It splits them by position, as in the paper: **50,000 train / 10,000 validation / 10,000 test**
(positions 0–49,999 / 50,000–59,999 / 60,000–69,999). The result is:

```
HQFD/<domain>/{train_set, val_set, test_set}/      domain = real, sg1, sg2, sg3, sgxl, sdv14, sdv21
```

Each image is stored as a **256×256 JPEG (quality 95, Lanczos downsampling)**: this is the copy of
HQFD the paper's experiments were run on. The models then resize it to 224×224.
`--mode symlink` or `--mode copy` keeps the original 1024×1024 files instead (the paper's numbers
were not obtained on these).

Point the code to the dataset with `--data_root /path/to/HQFD`, or `export HQFD_ROOT=/path/to/HQFD`.
Please respect the licenses of the original datasets: FFHQ is CC BY-NC-SA 4.0 and not for
facial-recognition development. To use another dataset or order, see [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## 3. Initial detectors

Every method starts from a ResNet-50 trained on the real set plus the first domain of the order.
Train the three detectors used by the four orders. The protocol is the one of the paper's
detectors: ImageNet initialisation, SGD (lr 1e-3, momentum 0.9, weight decay 1e-4), 10 epochs,
keeping the epoch with the best validation accuracy:

```sh
python pretrain.py --domain sg1     # chronological, gan_first  -> checkpoints/hqfd_sg1_resnet50.pth
python pretrain.py --domain sdv14   # diffusion_first           -> checkpoints/hqfd_sdv14_resnet50.pth
python pretrain.py --domain sg2     # random                    -> checkpoints/hqfd_sg2_resnet50.pth
```

They use only the train and validation parts, so no test image is seen before the continual evaluation.

## 4. Running

One sequence:

```sh
python train.py --method cfd_rr   --order chronological
python train.py --method finetune --order gan_first
python train.py --method icarl    --order diffusion_first
```

All methods on all four orders, then the summary table:

```sh
bash scripts/run_hqfd.sh                       # METHODS=..., ORDERS=..., SEEDS="0 1 2" to restrict or repeat
python summarize.py
```

Quick check that everything is wired up (a few minutes, numbers meaningless):

```sh
python train.py --method cfd_rr --num_samples 200 --epochs 1 --num_anchors 100
```

| Order (`--order`) | Sequence | Initial detector |
|---|---|---|
| `chronological` | SG → SG2 → SDv1.4 → SG3 → SG-XL → SDv2.1 | SG |
| `gan_first` | SG → SG2 → SG3 → SG-XL → SDv1.4 → SDv2.1 | SG |
| `diffusion_first` | SDv1.4 → SDv2.1 → SG → SG2 → SG3 → SG-XL | SDv1.4 |
| `random` | SG2 → SDv1.4 → SG-XL → SG3 → SDv2.1 → SG | SG2 |

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--epochs` / `--batch_size` / `--lr` | 10 / 64 / 1e-3 | Adam, same protocol for every method |
| `--num_anchors` | 10000 | K, number of real anchors (CFD-RR) |
| `--head` | `linear` | `mlp` for the head ablation (Tab. 6a) |
| `--no_seq_init` | off | re-initialise the classifier at every step (Tab. 5) |
| `--icarl_onehot_scores` | off | score iCaRL with one-hot predictions (see *Notes*) |
| `--seed` | 0 | run seed; the train/test split is fixed by the benchmark |
| `--num_samples` | all | debug only: N training images per class |
| `--save_predictions` / `--save_model` | off | final per-image scores / final weights |

## 5. Outputs and metrics

Each run writes `results/<benchmark>/<order>/<method>[_<tag>]/seed<k>/`:

* `auc_matrix.csv`, `balanced_accuracy_matrix.csv`, ...: row 0 is the zero-shot
  evaluation; row *i* is after training on task *i*; column *j* is test domain *j*
  (the shared real test set plus the fakes of domain *j*);
* `metrics.json`: all matrices and the summary metrics;
* `config.json`: the exact arguments; `split.json`: image counts and a checksum of the
  test lists (with `--save_predictions`, also `test_images.json` and `final_predictions.npz`).

The summary metrics follow Sec. 5.2 of the paper:

* **C**: final average over all domains (Eq. 5).
* **BWT**: backward transfer, A_{T,j} − A_{j,j} (Eq. 6); closer to 0 means less forgetting.
* **FWT**: forward transfer, A_{j−1,j} − b_j, where b_j is the zero-shot score (Eq. 7).
* **next**: A_{j−1,j}, the score on the next domain before training on it. It is
  comparable across methods because it does not depend on b_j (Sec. 5.4).

They are computed on ROC-AUC and on balanced accuracy at threshold 0.5 (*ACC* in the paper).

## 6. Code structure

```
configs/hqfd.yaml        benchmark: folders, split, orders, initial detectors
cfdrr/data.py            benchmark loading, train/val/test split, dataset
cfdrr/models.py          ResNet-50 detector
cfdrr/methods/           one file per method + registry (base.py = interface)
cfdrr/trainer.py         continual loop and evaluation (shared by all methods)
cfdrr/metrics.py         per-task metrics and C / BWT / FWT
train.py                 run one sequence
pretrain.py              train an initial detector
summarize.py             tables from results/
tools/prepare_hqfd.py    build HQFD from the original datasets
```

To add a method, see [docs/ADDING_A_METHOD.md](docs/ADDING_A_METHOD.md). Most methods fit in about 30 lines.

## 7. Notes

* **Frozen means frozen.** For CFD-RR the backbone is kept in `eval()` mode, so its
  BatchNorm statistics and r(x) never change during the sequence.
* **Zero-shot row of CFD-RR.** Before the first step there are no anchors and no
  trained classifier, so the zero-shot scores are at chance (AUC 0.5). FWT is
  measured against this b_j, while the baselines start from the pretrained head.
  The `next` metric avoids this asymmetry (Sec. 5.4 of the paper).
* **iCaRL AUC.** By default iCaRL scores an image with softmax(−distance to the
  class prototypes), which gives a meaningful ROC curve. The paper's iCaRL numbers
  were computed from the one-hot nearest-prototype prediction: there, AUC equals
  balanced accuracy. Use `--icarl_onehot_scores` to reproduce them.
* The classifier is a 2-way softmax trained with cross-entropy. This is equivalent to
  the sigmoid/BCE formulation of Sec. 4.2.

## Citation

If you use this code or HQFD, please cite:

> G. Giuliani, N. Biondi, A. Ciamarra, R. Caldelli, A. Del Bimbo, Continual facial deepfake detection
> using relative representations, Computer Vision and Image Understanding (2026).

## Acknowledgements

This work was partially supported by the FIS project GUIDANCE (No. FIS2023-03251), funded by
the Italian Ministry of University and Research (MUR), and by the AI4Debunk project
(GA n. 101135757), funded by the EU Horizon Europe Programme.

## License

The code is released under the Apache 2.0 license, see [LICENSE](LICENSE). The datasets keep
their original licenses.
