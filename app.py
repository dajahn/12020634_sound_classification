"""Browse ESC-50 recordings and compare the two trained classifiers."""

from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from torch import nn
import yaml

from src.models.cnn_baseline import CNNBaselineLarge, ConvBlock
from src.models.panns_wrapper import PannsEmbeddingClassifier
from src.preprocessing import LogMelPreprocessor, PannsPreprocessor


ROOT = Path(__file__).resolve().parent
CNN_CHECKPOINT = ROOT / "outputs/checkpoints/cnn_baseline_best_100_epochs.pt"
# "legacy": architecture of the existing 100-epoch checkpoint.
# "current": instantiate CNNBaseline exactly as defined in the source.
# When the new weights arrive, set this to "current" and update CNN_CHECKPOINT.
CNN_ARCHITECTURE = "legacy"
PANNS_CHECKPOINT = ROOT / "outputs/checkpoints/panns_embedding_classifier_best.pt"


class LegacyCNNBaseline(nn.Module): # TODO delete me after adding the newest model
    """Four-block architecture used to train the existing 100-epoch checkpoint.

    This is a separate model definition, not a modification of CNNBaseline.
    All learned parameters are restored from the checkpoint during loading.
    """

    def __init__(self, num_classes: int = 50) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32, dropout=0.1),
            ConvBlock(32, 64, dropout=0.15),
            ConvBlock(64, 128, dropout=0.2),
            ConvBlock(128, 256, dropout=0.2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(features)))


@st.cache_data
def load_catalog() -> tuple[dict, pd.DataFrame]:
    with (ROOT / "configs/config.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    metadata = pd.read_csv(ROOT / config["dataset"]["metadata_path"])
    audio_dir = ROOT / config["dataset"]["audio_dir"]
    metadata = metadata[metadata["filename"].map(lambda name: (audio_dir / name).is_file())]
    return config, metadata.reset_index(drop=True)


@st.cache_resource
def load_model(
    kind: str,
    cnn_architecture: str = CNN_ARCHITECTURE,
    cnn_checkpoint: str = str(CNN_CHECKPOINT),
) -> tuple[nn.Module, dict]:
    checkpoint_path = Path(cnn_checkpoint) if kind == "cnn" else PANNS_CHECKPOINT
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    config = checkpoint["config"]
    if kind == "cnn":
        num_classes = int(config["dataset"]["num_classes"])
        if cnn_architecture == "legacy":
            model = LegacyCNNBaseline(num_classes=num_classes)
        elif cnn_architecture == "current":
            model = CNNBaselineLarge(num_classes=num_classes)
        else:
            raise ValueError("CNN_ARCHITECTURE must be 'legacy' or 'current'.")
    else:
        model = PannsEmbeddingClassifier(
            embedding_dim=int(state["classifier.2.weight"].shape[1]),
            num_classes=int(state["classifier.5.weight"].shape[0]),
        )
    # Never adapt layers or partially load weights to accommodate a mismatch.
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        if kind == "cnn":
            raise ValueError(
                f"CNN checkpoint {checkpoint_path.name} does not match the "
                f"'{cnn_architecture}' architecture. Select the matching "
                "CNN_ARCHITECTURE and CNN_CHECKPOINT in app.py."
            ) from error
        raise
    model.eval()
    return model, config


@st.cache_resource
def load_extractor(checkpoint_path: str):
    # Import lazily so an unavailable PANNs dependency does not hide CNN results.
    from src.models.panns_inference_adapter import PannsInferenceEmbeddingExtractor

    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"PANNs backbone checkpoint not found: {checkpoint_path}")
    return PannsInferenceEmbeddingExtractor(checkpoint_path=checkpoint_path, device="cpu")


@st.cache_data(max_entries=128, show_spinner=False)
def predict(kind: str, audio_path: str) -> list[float]:
    model, config = load_model(kind)
    audio = config["audio"]
    with torch.inference_mode():
        if kind == "cnn":
            feature = config["feature"]
            preprocessor = LogMelPreprocessor(
                sample_rate=int(audio["sample_rate_cnn"]),
                duration_seconds=float(audio["duration_seconds"]),
                n_mels=int(feature["n_mels"]),
                n_fft=int(feature["n_fft"]),
                hop_len=int(feature["hop_length"]),
            )
            inputs = preprocessor(audio_path).unsqueeze(0)
        else:
            inputs = saved_embedding(Path(audio_path).name)
            if inputs is None:
                preprocessor = PannsPreprocessor(
                    sample_rate=int(audio["sample_rate_panns"]),
                    duration_seconds=float(audio["duration_seconds"]),
                )
                extractor = load_extractor(str(ROOT / config["panns"]["checkpoint_path"]))
                inputs = extractor(preprocessor(audio_path).unsqueeze(0))
        return torch.softmax(model(inputs), dim=1).squeeze(0).tolist()


@st.cache_data
def saved_embedding(filename: str) -> torch.Tensor | None:
    """Use the same metadata order as the project's embedding export script."""
    config, _ = load_catalog()
    metadata = pd.read_csv(ROOT / config["dataset"]["metadata_path"])
    for split in ("train", "validation", "test"):
        rows = metadata[metadata["fold"].isin(config["splits"][f"{split}_folds"])].reset_index(drop=True)
        matches = rows.index[rows["filename"] == filename].tolist()
        if not matches:
            continue
        path = ROOT / config["panns"][f"{split}_embeddings_path"]
        if not path.is_file():
            return None
        data = torch.load(path, map_location="cpu", weights_only=False)
        labels = torch.tensor(rows["target"].tolist(), dtype=torch.long)
        if not torch.equal(data["labels"], labels) or len(data["embeddings"]) != len(rows):
            raise ValueError(f"Saved {split} embeddings do not match the dataset metadata.")
        return data["embeddings"][matches[0]:matches[0] + 1].float()
    return None


def display_name(label: str) -> str:
    return label.replace("_", " ").capitalize()


def main() -> None:
    st.set_page_config(page_title="Sound classification", page_icon="🎧", layout="wide")
    st.title("Sound classification")
    st.write("Listen to an ESC-50 recording and compare CNN baseline and PANNs predictions.")
    try:
        config, metadata = load_catalog()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not load the dataset: {error}")
        st.stop()

    test_only = st.checkbox("Show test recordings only", value=True)
    choices = metadata
    if test_only:
        choices = choices[choices["fold"].isin(config["splits"]["test_folds"])]
    if choices.empty:
        st.warning("No recordings are available. Check the dataset audio directory.")
        st.stop()

    filename = str(st.selectbox("Select a sound file", choices["filename"].tolist()))
    row = choices.loc[choices["filename"] == filename].iloc[0]
    audio_path = ROOT / config["dataset"]["audio_dir"] / filename
    st.audio(audio_path.read_bytes(), format="audio/wav")
    st.metric("Correct classification", display_name(row["category"]))
    split = next(
        (name for name in ("train", "validation", "test")
         if int(row["fold"]) in config["splits"][f"{name}_folds"]),
        "unknown",
    )
    st.caption(f"Fold {row['fold']} · {split.capitalize()} split · {len(choices)} available recordings")
    if split != "test":
        st.info("This recording belongs to the training or validation split.")

    labels = metadata.drop_duplicates("target").set_index("target")["category"].to_dict()
    for column, kind, title, checkpoint in zip(
        st.columns(2), ("cnn", "panns"), ("CNN baseline", "PANNs"),
        (CNN_CHECKPOINT, PANNS_CHECKPOINT),
    ):
        with column:
            st.subheader(title)
            try:
                with st.spinner(f"Running {title}…"):
                    probabilities = predict(kind, str(audio_path))
                top = sorted(range(len(probabilities)), key=probabilities.__getitem__, reverse=True)[:3]
                st.metric("Prediction", display_name(labels[top[0]]), f"{probabilities[top[0]]:.1%} confidence", delta_color="off")
                if top[0] == int(row["target"]):
                    st.success("Matches the correct classification")
                else:
                    st.warning("Does not match the correct classification")
                st.dataframe(pd.DataFrame({
                    "Class": [display_name(labels[index]) for index in top],
                    "Probability": [f"{probabilities[index]:.1%}" for index in top],
                }), hide_index=True, width="stretch")
                st.caption(f"Checkpoint: {checkpoint.name}")
            except Exception as error:
                st.error(f"{title} prediction unavailable: {error}")


if __name__ == "__main__":
    main()
