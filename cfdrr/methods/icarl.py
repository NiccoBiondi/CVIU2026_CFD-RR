"""iCaRL, rehearsal-free version used as a baseline in the paper (Sec. 5.1).

Following the rehearsal-free protocol, no exemplars are stored:
  * training: cross-entropy on the current task + knowledge distillation
    (KL divergence, temperature T) towards the model of the previous step;
  * inference: nearest-class-mean classifier on the backbone embedding, with one
    prototype per class (Real, Fake) computed on the current training set after
    each task. Before the first task the detector head is used.
"""

import copy

import torch
import torch.nn.functional as F

from .base import ContinualMethod
from . import register_method


@register_method('icarl')
class ICaRL(ContinualMethod):

    @staticmethod
    def add_args(parser):
        g = parser.add_argument_group('iCaRL')
        g.add_argument('--icarl_alpha', type=float, default=1.0,
                       help='Weight of the distillation term.')
        g.add_argument('--icarl_temperature', type=float, default=2.0,
                       help='Distillation temperature T.')
        g.add_argument('--icarl_onehot_scores', action='store_true',
                       help='Score test images with a one-hot vector of the nearest prototype '
                            'instead of the soft score softmax(-distance). This is how the iCaRL '
                            'AUC in the paper was computed: AUC then reduces to balanced accuracy.')

    def __init__(self, model, args, device):
        super().__init__(model, args, device)
        self.teacher = None
        self.prototypes = None      # [2, D], row c = mean embedding of class c

    def training_loss(self, x, y, task_id):
        logits = self.model(x)
        loss = F.cross_entropy(logits, y)
        if self.teacher is not None:
            T = self.args.icarl_temperature
            with torch.no_grad():
                target = F.softmax(self.teacher(x) / T, dim=1)
            kd = F.kl_div(F.log_softmax(logits / T, dim=1), target, reduction='batchmean')
            loss = loss + self.args.icarl_alpha * kd
        return loss

    @torch.no_grad()
    def after_task(self, task_id, train_set):
        self.model.eval()
        sums = torch.zeros(2, self.model.feature_dim, device=self.device)
        counts = torch.zeros(2, device=self.device)
        for x, y in self.loader(train_set):
            feats = self.model.features(x.to(self.device))
            y = y.to(self.device)
            sums.index_add_(0, y, feats)
            counts += torch.bincount(y, minlength=2).float()
        self.prototypes = sums / counts.clamp(min=1).unsqueeze(1)
        self.teacher = copy.deepcopy(self.model).eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def predict_logits(self, x):
        self.model.eval()
        if self.prototypes is None:
            return self.model(x)
        dist = torch.cdist(self.model.features(x), self.prototypes)     # [B, 2]
        if self.args.icarl_onehot_scores:
            return F.one_hot(dist.argmin(dim=1), 2).float()
        return -dist
