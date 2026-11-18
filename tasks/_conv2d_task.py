"""Fixed FP32 NCHW/OIHW cross-correlation task contract."""
import math

import numpy as np

KERNEL_ENTRY = "conv2d_f32"
PROTOTYPE = (
    "void conv2d_f32(const float* X, const float* W, const float* Bias, float* Y, "
    "int N, int Cin, int H, int W_in, int Cout, int K, int stride, int padding, "
    "int dilation, int groups, int bias_count)"
)
SHAPE_KEYS = ("N", "Cin", "H", "W_in", "Cout", "K", "stride", "padding", "dilation", "groups", "bias_count")
TENSOR_SHAPES = {
    "X": ("N", "Cin", "H", "W_in"),
    "W": ("Cout", "Cin_per_group", "K", "K"),
    "Bias": ("bias_count",),
    "Y": ("N", "Cout", "H_out", "W_out"),
}
ARGS = [(name, "in") for name in ("X", "W", "Bias")] + [("Y", "out")] + [
    (key, "scalar") for key in SHAPE_KEYS
]
OPERATOR = "conv2d"
DRIVER_SOURCE = "conv2d_driver.cpp"
DRIVER_HEADERS = ("allocated_output_driver.h",)
BASELINE_ENTRY = "at::conv2d"
LAYOUT = "row_major"
SEMANTICS = (
    "FP32 cross-correlation with zero padding, continuous NCHW X/Y and OIHW W. "
    "Bias is a Cout-element vector when bias_count > 0, otherwise the ABI passes NULL."
)
TOLERANCE = {"rtol": 1e-4, "atol": 1e-5}


def workload(label, input_shape, channels_out, kernel, stride, padding, dilation, groups, bias):
    n, channels_in, height, width = input_shape
    effective_kernel = dilation * (kernel - 1) + 1
    return dict(label=label, N=n, Cin=channels_in, H=height, W_in=width, Cout=channels_out,
                K=kernel, stride=stride, padding=padding, dilation=dilation, groups=groups,
                bias_count=channels_out if bias else 0, Cin_per_group=channels_in // groups,
                H_out=(height + 2 * padding - effective_kernel) // stride + 1,
                W_out=(width + 2 * padding - effective_kernel) // stride + 1)


def get_inputs(rng, shape):
    bound = 1 / math.sqrt(shape["Cin_per_group"] * shape["K"] ** 2)
    return {
        "X": rng.random(tuple(shape[key] for key in TENSOR_SHAPES["X"]), dtype=np.float32),
        "W": rng.uniform(-bound, bound, tuple(shape[key] for key in TENSOR_SHAPES["W"])).astype(np.float32),
        "Bias": rng.uniform(-bound, bound, shape["bias_count"]).astype(np.float32),
    }


def get_reference(inputs, shape):
    import torch

    torch.set_num_threads(1)
    with torch.inference_mode():
        bias = torch.from_numpy(inputs["Bias"]) if shape["bias_count"] else None
        output = torch.nn.functional.conv2d(
            torch.from_numpy(inputs["X"]), torch.from_numpy(inputs["W"]), bias,
            stride=shape["stride"], padding=shape["padding"],
            dilation=shape["dilation"], groups=shape["groups"])
        return {"Y": output.numpy()}


def FLOPS(shape):
    return 2 * math.prod(shape[k] for k in TENSOR_SHAPES["Y"]) * shape["Cin_per_group"] * shape["K"] ** 2


def BYTES(shape):
    return 4 * sum(math.prod(shape[k] for k in dims) for dims in TENSOR_SHAPES.values())


def export(task_name, *geometry):
    shape = workload(*geometry)
    return {
        "TASK_NAME": task_name, "KERNEL_ENTRY": KERNEL_ENTRY, "PROTOTYPE": PROTOTYPE,
        "ARGS": ARGS, "SHAPE_KEYS": SHAPE_KEYS, "TENSOR_SHAPES": TENSOR_SHAPES,
        "OPERATOR": OPERATOR, "SEMANTICS": SEMANTICS, "LAYOUT": LAYOUT,
        "DRIVER_SOURCE": DRIVER_SOURCE, "DRIVER_HEADERS": DRIVER_HEADERS,
        "BASELINE_ENTRY": BASELINE_ENTRY, "CONTRACT_SOURCE": __file__,
        "ALLOCATES_OUTPUT": True, "START_PREFLIGHT": True,
        "VARIANTS": [shape], "SHAPES": shape, "TOLERANCE": TOLERANCE,
        "get_inputs": get_inputs, "get_reference": get_reference, "FLOPS": FLOPS, "BYTES": BYTES,
    }
