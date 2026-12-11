"""Method registry: `@register_method('name')` makes a class available as --method name."""

METHODS = {}


def register_method(name):
    def wrap(cls):
        if name in METHODS:
            raise ValueError(f"method '{name}' registered twice")
        cls.name = name
        METHODS[name] = cls
        return cls
    return wrap


def build_method(name, model, args, device):
    if name not in METHODS:
        raise ValueError(f"unknown method '{name}', available: {sorted(METHODS)}")
    return METHODS[name](model, args, device)


# Import every method module so that its decorator runs.
from . import cfd_rr, finetune, icarl  # noqa: E402,F401
