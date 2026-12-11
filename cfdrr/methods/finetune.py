"""Baseline: naive sequential fine-tuning of the whole detector (Sec. 5.1)."""

from .base import ContinualMethod
from . import register_method


@register_method('finetune')
class Finetune(ContinualMethod):
    """Everything is inherited: Adam on all parameters, cross-entropy, no
    forgetting mitigation. The smallest possible method, a good template."""
