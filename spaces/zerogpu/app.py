import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import gradio as gr
import spaces
import torch

from indobert_rcnn import IndoBERTRCNNPipeline


MODEL_VERSION = "reyvoprawira/indobert-rcnn-stunting/pytorch/e50-warmstart/1"
MAX_BATCH_SIZE = 32
MAX_NOTE_LENGTH = 4000


def load_private_checkpoint() -> IndoBERTRCNNPipeline:
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise RuntimeError("The KAGGLE_API_TOKEN Space secret is required to download the private checkpoint.")

    with tempfile.TemporaryDirectory(prefix="indobert-checkpoint-") as directory:
        subprocess.run(
            [
                "kaggle",
                "models",
                "variations",
                "versions",
                "download",
                MODEL_VERSION,
                "--path",
                directory,
                "--untar",
                "--force",
            ],
            check=True,
        )
        checkpoints = list(Path(directory).rglob("*.pt"))
        if len(checkpoints) != 1:
            raise RuntimeError(f"Expected exactly one .pt checkpoint from Kaggle; found {len(checkpoints)}.")

        model = IndoBERTRCNNPipeline()
        model.load_checkpoint(str(checkpoints[0]))
        if not model.is_trained:
            raise RuntimeError("The downloaded checkpoint is not marked as trained.")
        return model


pipeline = load_private_checkpoint()


@spaces.GPU
def predict_batch(notes: Any) -> list[dict[str, str | float]]:
    if not isinstance(notes, list) or len(notes) > MAX_BATCH_SIZE:
        raise gr.Error(f"Input must be a JSON list of at most {MAX_BATCH_SIZE} notes.")
    if any(not isinstance(note, str) for note in notes):
        raise gr.Error("Every note must be a string.")
    if any(len(note) > MAX_NOTE_LENGTH for note in notes):
        raise gr.Error(f"Each note must be at most {MAX_NOTE_LENGTH} characters.")
    if not notes:
        return []

    try:
        raw_predictions = pipeline.predict(notes, batch_size=16)
        if len(raw_predictions) != len(notes):
            raise gr.Error("The model returned an unexpected number of predictions.")
        return [
            {
                "label_description": str(prediction["label_description"]),
                "confidence": float(prediction["confidence"]),
            }
            for prediction in raw_predictions
        ]
    finally:
        if pipeline.model is not None:
            pipeline.model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


demo = gr.Interface(
    fn=predict_batch,
    inputs=gr.JSON(label="Clinical notes"),
    outputs=gr.JSON(label="IndoBERT predictions"),
    api_name="predict",
    flagging_mode="never",
)

demo.queue(max_size=10).launch()
