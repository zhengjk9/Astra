"""Original optimizer, exposed without changing its update or scoring rules."""
from .engine.snes import PersistentSNES

__all__ = ['PersistentSNES']
