"""Configuration loader, schema validation, and random generator factory."""
from typing import Any, Dict, Optional, Tuple
from pathlib import Path
import yaml
import torch


def resolve_device(device_pref: Optional[str] = "auto") -> torch.device:
    """Resolve target execution device (CUDA, MPS, or CPU)."""
    if device_pref == "auto" or device_pref is None:
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device_pref)


def parse_training_steps(steps_cfg: Any, d: int) -> int:
    """Parse configurable training steps.
    Supports integer or expressions like '3000 + d' as specified in Becker et al. (2019, Section 4.1).
    """
    if isinstance(steps_cfg, int):
        return steps_cfg
    if isinstance(steps_cfg, str):
        # Safely evaluate simple linear expressions in d
        clean_expr = steps_cfg.replace(" ", "")
        safe_dict = {"d": d}
        try:
            return int(eval(clean_expr, {"__builtins__": {}}, safe_dict))
        except Exception as e:
            raise ValueError(f"Could not parse training steps expression '{steps_cfg}': {e}")
    raise TypeError(f"Invalid type for steps_per_network: {type(steps_cfg)}")


def load_config(config_path: str, product_config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load and merge YAML configuration files.
    
    Args:
        config_path: Path to runtime config (e.g., dev.yaml or paper.yaml)
        product_config_path: Optional path to product config (e.g., max_call.yaml)
        
    Returns:
        Merged configuration dictionary.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if product_config_path is not None:
        p_path = Path(product_config_path)
        if not p_path.is_file():
            raise FileNotFoundError(f"Product config file not found: {product_config_path}")
        with open(p_path, "r", encoding="utf-8") as pf:
            prod_config = yaml.safe_load(pf) or {}
        # Merge product section
        config["product"] = {**prod_config, **config.get("product", {})}

    # Set resolved device
    config["resolved_device"] = resolve_device(config.get("device", "auto"))
    return config


def create_generators(seeds: Dict[str, int], device: torch.device) -> Tuple[torch.Generator, torch.Generator, torch.Generator]:
    """Create distinct independent PyTorch RNG generators for training, lower bound, and upper bound.
    
    Becker et al. (2019, Section 3.1 & 3.2):
    Training paths, lower-bound test paths, and dual upper-bound paths must be independent.
    
    Args:
        seeds: Dictionary with keys 'train', 'lower_bound', 'upper_bound'.
        device: Target execution device.
        
    Returns:
        Tuple of (train_generator, lower_bound_generator, upper_bound_generator).
    """
    required = ["train", "lower_bound", "upper_bound"]
    for k in required:
        if k not in seeds:
            raise KeyError(f"Missing required seed key '{k}' in seeds config.")

    # Generator creation for torch
    # Note: torch.Generator(device) is supported for 'cpu' and 'cuda'
    dev_str = device.type
    g_train = torch.Generator(device=dev_str)
    g_train.manual_seed(seeds["train"])

    g_lower = torch.Generator(device=dev_str)
    g_lower.manual_seed(seeds["lower_bound"])

    g_upper = torch.Generator(device=dev_str)
    g_upper.manual_seed(seeds["upper_bound"])

    return g_train, g_lower, g_upper
