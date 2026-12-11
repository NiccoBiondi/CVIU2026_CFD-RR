# Adding a continual-learning method

A method is one Python file in `cfdrr/methods/`. It subclasses `ContinualMethod`
and overrides only the steps it changes. The trainer, data, evaluation and metrics
are shared, so every method is compared under exactly the same protocol.

## 1. The interface

`cfdrr/methods/base.py`, called by `cfdrr/trainer.py` in this order:

```
method = Method(detector, args, device)        # __init__: wrap or modify the model
method.optimizer = method.make_optimizer(lr)   # once; Adam state is kept across tasks
evaluate                                       # zero-shot row (predict_logits)
for t, task in enumerate(order):
    method.before_task(t, train_set)
    for epoch in range(epochs):
        method.train_mode()
        for x, y in train_loader:              # shuffled, batch_size images
            loss = method.training_loss(x, y, t)
            loss.backward(); optimizer.step()
    method.after_task(t, train_set)
    evaluate                                   # one row of every matrix
```

| Hook | Default | Override it to... |
|---|---|---|
| `add_args(parser)` | nothing | add command-line options (prefix them with the method name) |
| `__init__(model, args, device)` | `self.model = model` | swap the head, wrap the model, create buffers |
| `trainable_parameters()` | params with `requires_grad` | restrict what the optimizer updates |
| `make_optimizer(lr)` | `Adam(trainable_parameters())` | use another optimizer |
| `train_mode()` | `model.train()` | keep frozen parts in `eval()` (BatchNorm) |
| `training_loss(x, y, t)` | cross-entropy | add regularisation or distillation terms |
| `before_task(t, train_set)` | nothing | set up anchors, snapshot weights, reset heads |
| `after_task(t, train_set)` | nothing | compute prototypes or Fisher information, store a teacher |
| `predict_logits(x)` | `model(x)` in eval mode | change inference; return `[B, 2]` |
| `state_dict()` | model weights | choose what `--save_model` writes |

Conventions:

* `predict_logits` returns 2 scores per image. The trainer uses `softmax(...)[:, 1]`
  as the fake probability (AUC) and `argmax` as the label (balanced accuracy).
  Any monotone score works. Note that one-hot scores make AUC equal to balanced accuracy.
* `train_set.targets` holds the labels (0 = real, 1 = fake), and `self.loader(dataset)`
  builds a non-shuffled DataLoader with the run's batch size and workers.
* `self.optimizer` exists from the first hook on. If you reset parameters in place,
  also drop their state: `self.optimizer.state.pop(p, None)`.
* Rehearsal-free protocol: do not keep fake images of previous tasks. Statistics,
  model copies and prototypes are fine.

## 2. Example: EWC in about 40 lines

Create `cfdrr/methods/ewc.py`:

```python
import torch
import torch.nn.functional as F

from .base import ContinualMethod
from . import register_method


@register_method('ewc')
class EWC(ContinualMethod):

    @staticmethod
    def add_args(parser):
        g = parser.add_argument_group('EWC')
        g.add_argument('--ewc_lambda', type=float, default=100.0)
        g.add_argument('--ewc_batches', type=int, default=64, help='Batches used for the Fisher.')

    def __init__(self, model, args, device):
        super().__init__(model, args, device)
        self.fisher, self.anchor = None, None

    def training_loss(self, x, y, task_id):
        loss = F.cross_entropy(self.model(x), y)
        if self.fisher is not None:
            penalty = sum((f * (p - a) ** 2).sum() for p, f, a in
                          zip(self.model.parameters(), self.fisher, self.anchor))
            loss = loss + self.args.ewc_lambda / 2 * penalty
        return loss

    def after_task(self, task_id, train_set):
        params = list(self.model.parameters())
        fisher = [torch.zeros_like(p) for p in params]
        self.model.eval()
        for b, (x, y) in enumerate(self.loader(train_set, shuffle=True)):
            if b == self.args.ewc_batches:
                break
            self.model.zero_grad()
            F.cross_entropy(self.model(x.to(self.device)), y.to(self.device)).backward()
            for f, p in zip(fisher, params):
                f += p.grad.detach() ** 2 / self.args.ewc_batches
        self.fisher = fisher if self.fisher is None else [a + b for a, b in zip(self.fisher, fisher)]
        self.anchor = [p.detach().clone() for p in params]
```

Register it by importing the module at the bottom of `cfdrr/methods/__init__.py`:

```python
from . import cfd_rr, finetune, icarl, ewc  # noqa
```

Then run it:

```sh
python train.py --method ewc --order chronological --ewc_lambda 100
```

`train.py --help` now lists `--ewc_lambda`. Results land in
`results/hqfd/chronological/ewc/seed0/`, and `summarize.py` picks them up.

## 3. Patterns from the methods in this repo

* **Freeze a backbone and train a new head** (`cfd_rr.py`): build the new module in
  `__init__`, set `requires_grad=False` on the backbone, and override `train_mode` so
  that the frozen part stays in `eval()`. The optimizer only sees what is trainable,
  because it is created after `__init__`.
* **Distil from the previous step** (`icarl.py`): in `after_task` store
  `copy.deepcopy(self.model).eval()` as a teacher, and add the KL term in `training_loss`.
* **Change the decision rule** (`icarl.py`): compute class statistics in `after_task`
  and return your own scores from `predict_logits`.
* **Sanity check**: `python train.py --method <name> --num_samples 200 --epochs 1`
  runs the whole sequence in a few minutes.
