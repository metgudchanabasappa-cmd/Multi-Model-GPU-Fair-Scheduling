import threading
import time
import numpy as np
import openvino as ov

from backend.models.model_factory import create_all_models


class AsyncInferenceEngine:
    """AsyncInferQueue wrapper; timings are submission-to-callback durations."""

    def __init__(self, jobs=2, device="GPU"):
        self.core = ov.Core()
        self.models = create_all_models()
        self.queues = {}
        self.results = []
        self.lock = threading.Lock()

        for name, model in self.models.items():
            compiled = self.core.compile_model(model, device)
            queue = ov.AsyncInferQueue(compiled, jobs=jobs)
            queue.set_callback(self._callback)
            self.queues[name] = queue

    def _callback(self, infer_request, user_data):
        request, submitted_at = user_data
        completed_at = time.perf_counter()
        try:
            output = infer_request.get_output_tensor().data.tolist()
            result = {
                "request_id": request.request_id,
                "model": request.model_name,
                "output": output,
                "execution_time_ms": (completed_at - submitted_at) * 1000,
                "waiting_time_ms": (submitted_at - request.created_at) * 1000,
            }
            with self.lock:
                self.results.append(result)
        except Exception as exc:
            with self.lock:
                self.results.append({"request_id": request.request_id,
                                     "model": request.model_name,
                                     "error": str(exc)})

    def submit(self, request):
        queue = self.queues[request.model_name]
        input_data = np.asarray(request.input_data, dtype=np.float32).reshape(1, -1)
        submitted_at = time.perf_counter()
        queue.start_async({0: input_data}, (request, submitted_at))

    def wait_all(self):
        for queue in self.queues.values():
            queue.wait_all()
        with self.lock:
            return list(self.results)
