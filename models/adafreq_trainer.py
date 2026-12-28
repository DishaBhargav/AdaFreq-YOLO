from ultralytics.models.yolo.detect import DetectionTrainer
from models.wavelet_gate import ResidualWaveGate


def wave_gate_hook(module, inputs):
    x = inputs[0]
    return (module.wave_gate(x),)


def saved_wave_gate(weights):
    """Return the WaveGate stored in a checkpoint model, or None if it has none."""
    layers = getattr(weights, "model", None)
    return getattr(layers[0], "wave_gate", None) if layers is not None else None


class AdaFreqDetectionTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        # Ultralytics builds a plain YOLO here, so any trained WaveGate in `weights`
        # is dropped. Attach the gate, then copy its trained values back.
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        first_layer = model.model[0]
        if not hasattr(first_layer, "wave_gate"):
            first_layer.add_module("wave_gate", ResidualWaveGate(in_channels=3))
            first_layer.register_forward_pre_hook(wave_gate_hook)
        trained = saved_wave_gate(weights)
        if trained is not None:
            first_layer.wave_gate.load_state_dict(trained.float().state_dict())
        return model
