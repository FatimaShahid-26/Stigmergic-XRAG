
"""Stigmergic-XRAG research and prediction package."""

__all__ = ["ResearchPipeline"]


def __getattr__(name):

    if name == "ResearchPipeline":

        from .pipeline import ResearchPipeline

        globals()["ResearchPipeline"] = ResearchPipeline

        return ResearchPipeline

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )
