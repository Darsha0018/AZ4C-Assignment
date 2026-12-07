from .config import load_local_env

load_local_env()

from .qa import answer

__all__ = ["answer"]
