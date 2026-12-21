from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import mlflow
import numpy as np
import onnxruntime as ort
import torch
from omegaconf import DictConfig
from rationai.mlkit import autolog
from rationai.mlkit.lightning.loggers import MLFlowLogger


class Virchow2Model(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, channel: int | None) -> None:
        super().__init__()
        self.model = model
        self.channel = channel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedding = x.reshape(x.shape[0], -1)  # [B, 2, 1280] -> [B, 2560]
        logits = self.model(embedding)
        probs = torch.softmax(logits, dim=1)
        if self.channel is None:
            return probs
        return probs[:, self.channel].unsqueeze(1)


def test_batching(model: Virchow2Model, onnx_path: str) -> None:
    session = ort.InferenceSession(onnx_path)
    for batch_size in (1, 4):
        x = torch.randn(batch_size, 2, 1280, dtype=torch.float32)
        y = session.run(None, {"input": x.numpy()})[0]
        with torch.no_grad():
            np.testing.assert_allclose(y, model(x).numpy(), atol=1e-5)


@hydra.main(config_path="../configs", config_name="deployment", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:

    ckpt_path = mlflow.artifacts.download_artifacts(config.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = hydra.utils.instantiate(config.model)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    model_wrapper = Virchow2Model(model, config.channel)

    # batch size, num tokens (cls, patch mean), token dims
    input_example = torch.randn(2, 2, 1280, dtype=torch.float32)

    with TemporaryDirectory() as tmp_dir:
        onnx_path = str(Path(tmp_dir) / config.onnx_name)

        torch.onnx.export(
            model_wrapper,
            (input_example,),
            onnx_path,
            external_data=False,  # save the weights externaly as .data or inside the .onnx
            input_names=["input"],  # names assigned to the graph input nodes
            output_names=["output"],  # names assigned to the graph output nodes
            dynamic_shapes={
                "x": {0: torch.export.Dim("batch_size")}
            },  # allow the model to dynamically determine batch size dimensions instead of 2 given by inpute_example
        )

        test_batching(model_wrapper, onnx_path)

        h = sha256(Path(onnx_path).read_bytes()).hexdigest()
        logger.log_hyperparams({"onnx_sha256": h})
        logger.log_artifact(onnx_path, artifact_path="model")


if __name__ == "__main__":
    main()
