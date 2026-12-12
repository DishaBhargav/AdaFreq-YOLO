import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from models.wavelet_gate import ResidualWaveGate
from models.train_adafreq import wave_gate_hook


class AdaFreqDetectionTrainer(DetectionTrainer):
    """
    Custom Ultralytics trainer that preserves AdaFreq-YOLO integration.

    Builds the correct dataset-specific YOLO detection head, transfers
    pretrained YOLO weights, and attaches WaveGate before training.
    """

    def get_model(self, cfg=None, weights=None, verbose=True):
        # Build the standard YOLO model with the dataset's number of classes.
        # Transfer pretrained weights when provided.
        model = super().get_model(
            cfg=cfg,
            weights=weights,
            verbose=verbose
        )

        # Attach WaveGate to the first YOLO layer.
        first_layer = model.model[0]

        if not hasattr(first_layer, "wave_gate"):
            first_layer.add_module(
                "wave_gate",
                ResidualWaveGate(in_channels=3)
            )

            first_layer.register_forward_pre_hook(wave_gate_hook)

        return model
