from .environment import MarketEnvironment
from .run_type import RunMode

__all__ = ["MarketEnvironment", "LLMAgent", "RunMode"]


def __getattr__(name: str):
    if name == "LLMAgent":
        from .agent import LLMAgent

        return LLMAgent
    raise AttributeError(f"module 'puppy' has no attribute {name!r}")
