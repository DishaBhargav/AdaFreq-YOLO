
from ultralytics.models.yolo.detect import DetectionTrainer
from models.wavelet_gate import ResidualWaveGate


def wave_gate_hook(module, inputs):
    """
    Apply WaveGate to the input of the first YOLO layer.
    """
    x = inputs[0]
    return (module.wave_gate(x),)


class AdaFreqDetectionTrainer(DetectionTrainer):
    """
    Custom trainer that attaches WaveGate to the first YOLO layer.
    """

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(
            cfg=cfg,
            weights=weights,
            verbose=verbose
        )

        first_layer = model.model[0]

        if not hasattr(first_layer, "wave_gate"):
            first_layer.add_module(
                "wave_gate",
                ResidualWaveGate(in_channels=3)
            )

            first_layer.register_forward_pre_hook(wave_gate_hook)

        return model
