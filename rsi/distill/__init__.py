"""Distillation helpers: turn graded teacher trajectories into SFT data for a student model."""

__all__ = ["ExportError", "export_sft"]


def __getattr__(name):  # lazy, so ``python -m rsi.distill.export`` does not import the module twice
    if name in __all__:
        from . import export

        return getattr(export, name)
    raise AttributeError(name)
