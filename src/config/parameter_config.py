"""Compatibility imports for callers using the original module name."""
from src.config.config import PARAMS_PATH, ROOT_DIR, load_config, params_config

__all__ = ["PARAMS_PATH", "ROOT_DIR", "load_config", "params_config"]
