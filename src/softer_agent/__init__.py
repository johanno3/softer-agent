"""softer-agent: configure and run SofTer CDI simulations from a text description."""

from .config import ConfigError, SimulationConfig, build_plan, config_from_dict, load_config

__version__ = "0.1.0"
__all__ = ["ConfigError", "SimulationConfig", "build_plan", "config_from_dict", "load_config"]
