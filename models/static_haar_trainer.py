from ultralytics.models.yolo.detect import DetectionTrainer
from models.static_haar import StaticHaarGate


def static_haar_hook(module, inputs):
    return (module.static_haar(inputs[0]),)


class StaticHaarTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        # As in AdaFreqDetectionTrainer: attach the module, then restore its trained values.
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        first_layer = model.model[0]
        if not hasattr(first_layer, "static_haar"):
            first_layer.add_module("static_haar", StaticHaarGate(in_channels=3))
            first_layer.register_forward_pre_hook(static_haar_hook)
        layers = getattr(weights, "model", None)
        trained = getattr(layers[0], "static_haar", None) if layers is not None else None
        if trained is not None:
            first_layer.static_haar.load_state_dict(trained.float().state_dict())
        return model
