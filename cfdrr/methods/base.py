"""Base class of a continual-learning method, and the fine-tuning Baseline.

See "Adding a method" in README.md."""

import torch
import torch.nn.functional as F

from . import register_method


class ContinualMethod:
    """Owns the model and decides how it is trained and how it predicts.

    The trainer (cfdrr/trainer.py) drives every method the same way:

        method = Method(detector, args, device)
        method.optimizer = method.make_optimizer(args.lr)   # once, state kept across tasks
        evaluate(method)                                 # zero-shot row
        for t, task in enumerate(order):
            method.before_task(t, train_set)
            for each epoch:
                method.train_mode()
                for x, y in train_loader:
                    loss = method.training_loss(x, y, t); loss.backward(); optimizer.step()
            method.after_task(t, train_set)
            evaluate(method)                             # uses method.predict_logits

    Override only what your method changes.
    """

    #: name used on the command line (--method) and in result folders
    name = None

    def __init__(self, model, args, device):
        self.model = model.to(device)
        self.args = args
        self.device = device
        self.optimizer = None   # set by the trainer right after construction

    # ---- command line ----------------------------------------------------
    @staticmethod
    def add_args(parser):
        """Add method-specific command-line options (prefix them with the method name)."""

    # ---- optimisation ----------------------------------------------------
    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def make_optimizer(self, lr):
        return torch.optim.Adam(self.trainable_parameters(), lr=lr)

    def train_mode(self):
        """Called at the start of every epoch."""
        self.model.train()

    def training_loss(self, x, y, task_id):
        return F.cross_entropy(self.model(x), y)

    # ---- task boundaries -------------------------------------------------
    def before_task(self, task_id, train_set):
        """Called before training on task `task_id` (0-based)."""

    def after_task(self, task_id, train_set):
        """Called after training on task `task_id`, before its evaluation."""

    # ---- inference -------------------------------------------------------
    @torch.no_grad()
    def predict_logits(self, x):
        """[B, 2] scores. softmax(...)[:, 1] is the fake probability, argmax the label."""
        self.model.eval()
        return self.model(x)

    # ---- helpers -----------------------------------------------------------
    def loader(self, dataset, shuffle=False, batch_size=None):
        return torch.utils.data.DataLoader(
            dataset, batch_size=batch_size or self.args.batch_size, shuffle=shuffle,
            num_workers=self.args.num_workers, pin_memory=self.device.type == 'cuda')

    def state_dict(self):
        """What --save_model writes. Override to save extra state (e.g. anchors)."""
        return {'model': self.model.state_dict()}


@register_method('finetune')
class Finetune(ContinualMethod):
    """Baseline of the paper (Sec. 5.1): naive sequential fine-tuning of the whole
    detector. Everything is inherited: Adam on all parameters, cross-entropy, no
    forgetting mitigation."""
