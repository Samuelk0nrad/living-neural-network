"""Brains. Each module here defines `BRAIN`, a subclass of `lab.api.Brain`."""

from ast import literal_eval
from importlib import import_module


def load(spec: str):
    """Turn `module` or `module:key=value,key=value` into a function `seed -> Brain`."""
    module, _, options = spec.partition(":")
    kwargs = {}
    for item in filter(None, options.split(",")):
        key, _, value = item.partition("=")
        kwargs[key] = literal_eval(value)
    cls = import_module(f"lab.brains.{module}").BRAIN
    return lambda seed: cls(seed=seed, **kwargs)
