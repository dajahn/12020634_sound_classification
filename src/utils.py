from pathlib import Path
from typing import Any


def build_checkpoint_cnn_path(config: dict[str, Any], model_type: str) -> Path:
    """
    Build the checkpoint path for the CNN model based on the configuration and model type.
    """
    if model_type not in ["small", "large", "large_three_linear"]:
        raise ValueError(f"Invalid model type: {model_type}")

    checkpoint_path = Path(str(config["cnn"][f"checkpoint_path_{model_type}"]) + f"_epochs_{int(config['training']['epochs'])}.{config['cnn']['checkpoint_file_format']}")
    return checkpoint_path
