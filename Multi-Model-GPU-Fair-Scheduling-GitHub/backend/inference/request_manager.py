from collections import deque
import threading
import time
import uuid


class Request:
    def __init__(self, model_name, input_data):
        self.request_id = str(uuid.uuid4())[:8]
        self.model_name = model_name
        self.input_data = input_data
        self.created_at = time.perf_counter()
        self.started_at = None
        self.completed_at = None

    def __repr__(self):
        return f"Request(id={self.request_id}, model={self.model_name})"


class RequestManager:
    def __init__(self):
        self.queues = {
            "Model_A": deque(),
            "Model_B": deque(),
            "Model_C": deque(),
        }
        self.queue_lock = threading.RLock()

    def add_request(self, model_name, input_data):
        if model_name not in self.queues:
            raise ValueError(f"Unknown model: {model_name}")

        with self.queue_lock:
            request = Request(model_name, input_data)
            self.queues[model_name].append(request)
            return request

    def show_queues(self):
        with self.queue_lock:
            return {name: len(queue) for name, queue in self.queues.items()}
