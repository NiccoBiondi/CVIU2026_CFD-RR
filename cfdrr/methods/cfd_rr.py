"""CFD-RR: Continual Facial Deepfake detection with Relative Representations (Sec. 4).

  z(x)  = phi(x) / ||phi(x)||                      frozen backbone embedding    (Eq. 2)
  a_k   = z(x_k^r), k = 1..K                       K real anchors, fixed        (Eq. 3)
  r(x)  = [z(x)^T a_1, ..., z(x)^T a_K]            relative representation      (Eq. 4)
  D_t   = softmax(g_t(r(x)))                       only g_t is trained          (Sec. 4.2)

The backbone of the initial detector (trained on T^r + T^f_1) is frozen, kept in
eval mode, and the anchors are sampled uniformly from the real TRAINING set once,
before the first task. g_t is carried over from step to step (sequential init).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import ContinualMethod
from . import register_method


class RelativeHead(nn.Module):
    """Cosine similarity to fixed anchors, followed by a linear (or MLP) classifier."""

    def __init__(self, in_dim, num_anchors, head='linear', mlp_hidden=512):
        super().__init__()
        self.register_buffer('anchors', torch.zeros(num_anchors, in_dim))   # stored L2-normalised
        self.register_buffer('ready', torch.tensor(False))
        if head == 'linear':
            self.classifier = nn.Linear(num_anchors, 2)
        elif head == 'mlp':
            self.classifier = nn.Sequential(nn.Linear(num_anchors, mlp_hidden), nn.ReLU(),
                                            nn.Linear(mlp_hidden, 2))
        else:
            raise ValueError(f"unknown head {head!r}")

    def set_anchors(self, feats):
        self.anchors.copy_(F.normalize(feats, dim=1))
        self.ready.fill_(True)

    def relative(self, feats):
        return F.normalize(feats, dim=1) @ self.anchors.t()

    def forward(self, feats):
        return self.classifier(self.relative(feats))


class CFDRRModel(nn.Module):
    def __init__(self, detector, num_anchors, head='linear', mlp_hidden=512):
        super().__init__()
        self.backbone = detector               # only .features() is used
        self.head = RelativeHead(detector.feature_dim, num_anchors, head, mlp_hidden)
        for p in self.backbone.parameters():
            p.requires_grad = False

    def forward(self, x):
        with torch.no_grad():
            feats = self.backbone.features(x)
        return self.head(feats)


@register_method('cfd_rr')
class CFDRR(ContinualMethod):

    @staticmethod
    def add_args(parser):
        g = parser.add_argument_group('CFD-RR')
        g.add_argument('--num_anchors', type=int, default=10000,
                       help='K, number of real anchors (paper default: 10,000).')
        g.add_argument('--head', choices=['linear', 'mlp'], default='linear',
                       help='Classifier g on top of r(x) (ablation Tab. 6a).')
        g.add_argument('--mlp_hidden', type=int, default=512,
                       help='Hidden size of the MLP head (--head mlp).')
        g.add_argument('--no_seq_init', action='store_true',
                       help='Re-initialise g at every task (ablation "Seq. init. off", Tab. 5).')

    def __init__(self, model, args, device):
        super().__init__(CFDRRModel(model, args.num_anchors, args.head, args.mlp_hidden),
                         args, device)

    def train_mode(self):
        # Only the head trains; the backbone stays in eval mode so that its
        # BatchNorm statistics, and therefore r(x), never change.
        self.model.eval()
        self.model.head.train()

    def before_task(self, task_id, train_set):
        if task_id == 0:
            self._select_anchors(train_set)
        elif self.args.no_seq_init:
            # Reset in place and drop the Adam moments of the head, so the
            # classifier really starts from scratch at this task.
            for m in self.model.head.classifier.modules():
                if hasattr(m, 'reset_parameters'):
                    m.reset_parameters()
            for p in self.model.head.classifier.parameters():
                self.optimizer.state.pop(p, None)

    @torch.no_grad()
    def _select_anchors(self, train_set):
        """Uniformly sample K real images of the training set and embed them once."""
        real_idx = [i for i, y in enumerate(train_set.targets) if y == 0]
        k = self.args.num_anchors
        if k > len(real_idx):
            raise ValueError(f"--num_anchors {k} > {len(real_idx)} real training images.")
        g = torch.Generator().manual_seed(self.args.seed)
        chosen = [real_idx[i] for i in torch.randperm(len(real_idx), generator=g)[:k].tolist()]
        loader = self.loader(torch.utils.data.Subset(train_set, chosen))
        self.model.eval()
        feats = torch.cat([self.model.backbone.features(x.to(self.device)) for x, _ in loader])
        self.model.head.set_anchors(feats)
        print(f"[CFD-RR] {k} real anchors selected and embedded.")

    @torch.no_grad()
    def predict_logits(self, x):
        self.model.eval()
        if not self.model.head.ready:
            # Zero-shot row: no anchors and no trained classifier yet, so the
            # detector is at chance level (b_j = 0.5 in FWT, see Sec. 5.4).
            return torch.zeros(x.size(0), 2, device=x.device)
        return self.model(x)

    def state_dict(self):
        return {'head': self.model.head.state_dict()}
