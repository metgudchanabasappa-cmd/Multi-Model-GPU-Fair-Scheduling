class GPUScheduler:
    """Thread-safe queue selector. Inference itself is handled by the engine."""

    def __init__(self, request_manager, weights=None):
        self.request_manager = request_manager
        self.queues = request_manager.queues
        self.queue_lock = request_manager.queue_lock
        self.model_names = list(self.queues.keys())
        self.rr_pointer = 0
        self.weights = weights or {
            "Model_A": 1, "Model_B": 1, "Model_C": 1
        }
        self.weighted_slots = []
        for model, weight in self.weights.items():
            if model in self.queues and weight > 0:
                self.weighted_slots.extend([model] * int(weight))
        self.wrr_pointer = 0

    def fcfs(self):
        with self.queue_lock:
            available = [
                (queue[0].created_at, model)
                for model, queue in self.queues.items() if queue
            ]
            if not available:
                return None
            _, selected_model = min(available)
            return self.queues[selected_model].popleft()

    def round_robin(self):
        with self.queue_lock:
            count = len(self.model_names)
            for _ in range(count):
                model = self.model_names[self.rr_pointer]
                self.rr_pointer = (self.rr_pointer + 1) % count
                if self.queues[model]:
                    return self.queues[model].popleft()
            return None

    def weighted_round_robin(self):
        with self.queue_lock:
            if not self.weighted_slots:
                return None
            count = len(self.weighted_slots)
            for _ in range(count):
                model = self.weighted_slots[self.wrr_pointer]
                self.wrr_pointer = (self.wrr_pointer + 1) % count
                if self.queues[model]:
                    return self.queues[model].popleft()
            return None
