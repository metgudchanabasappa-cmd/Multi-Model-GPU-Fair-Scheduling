import time
import numpy as np
import openvino as ov

from backend.models.model_factory import create_all_models


class InferenceEngine:
    """Sequential OpenVINO inference engine targeting the Intel GPU plugin."""

    def __init__(self, device="GPU"):
        self.core = ov.Core()
        self.models = create_all_models()
        self.compiled_models = {
            name: self.core.compile_model(model, device)
            for name, model in self.models.items()
        }
        self.execution_devices = {
            name: compiled.get_property("EXECUTION_DEVICES")
            for name, compiled in self.compiled_models.items()
        }

    def execute(self, request):
        model_name = request.model_name
        compiled = self.compiled_models[model_name]
        expected_shape = list(compiled.input(0).shape)
        input_data = np.asarray(request.input_data, dtype=np.float32).reshape(expected_shape)

        request.started_at = time.perf_counter()
        start = time.perf_counter()
        output = compiled([input_data])
        execution_time_ms = (time.perf_counter() - start) * 1000
        request.completed_at = time.perf_counter()

        waiting_time_ms = (
            (request.started_at - request.created_at) * 1000
            if request.created_at is not None else 0.0
        )

        output_tensor = next(iter(output.values()))
        return {
            "request_id": request.request_id,
            "model": model_name,
            "output": np.asarray(output_tensor).tolist(),
            "execution_device": self.execution_devices[model_name],
            "execution_time_ms": execution_time_ms,
            "waiting_time_ms": waiting_time_ms,
        }
