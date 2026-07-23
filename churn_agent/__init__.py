"""Deep agent that detects customer churn from quick-commerce activity data."""

__all__ = ["build_agent", "freeze_as_of"]


def __getattr__(name: str):
    # Lazy so that `import churn_agent` costs nothing and needs no API key.
    if name == "build_agent":
        from churn_agent.agent import build_agent

        return build_agent
    if name == "freeze_as_of":
        from churn_agent.config import freeze_as_of

        return freeze_as_of
    raise AttributeError(name)
