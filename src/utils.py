from pathlib import Path
from typing import Any


def build_checkpoint_cnn_path(config: dict[str, Any], model_type: str, epochs: int | None = None) -> Path:
    """
    Build the checkpoint path for the CNN model based on the configuration and model type.
    """
    if model_type not in ["small", "large", "large_three_linear"]:
        raise ValueError(f"Invalid model type: {model_type}")

    if epochs is None:
        epochs = int(config['training']['epochs'])

    checkpoint_path = Path(str(config["cnn"][f"checkpoint_path_{model_type}"]) + f"_epochs_{epochs}.{config['cnn']['checkpoint_file_format']}")
    return checkpoint_path
