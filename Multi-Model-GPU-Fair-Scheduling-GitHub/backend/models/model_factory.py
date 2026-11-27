import numpy as np
import openvino as ov
from openvino import opset13 as ops


def create_model(name, input_size, hidden_sizes, seed):
    """Create a deterministic, randomly initialized feed-forward benchmark model."""
    rng = np.random.default_rng(seed)
    input_node = ops.parameter([1, input_size], dtype=np.float32, name=f"{name}_input")
    current = input_node
    previous_size = input_size

    for hidden_size in hidden_sizes:
        weights = rng.normal(
            0, 0.1, (previous_size, hidden_size)
        ).astype(np.float32)
        current = ops.matmul(current, ops.constant(weights), False, False)
        current = ops.relu(current)
        previous_size = hidden_size

    return ov.Model([current], [input_node], name)


def create_all_models():
    return {
        "Model_A": create_model("Model_A", 4, [8, 4], 10),
        "Model_B": create_model("Model_B", 8, [32, 16, 8], 20),
        "Model_C": create_model("Model_C", 16, [64, 32, 16], 30),
    }
