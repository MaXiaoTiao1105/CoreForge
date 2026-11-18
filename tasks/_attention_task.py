"""Fixed pure FP32 SDPA with independent contiguous BHLD inputs."""
import math

import numpy as np

KERNEL_ENTRY = "sdpa_f32"
PROTOTYPE = (
    "void sdpa_f32(const float* Q, const float* K, const float* V, const float* Mask, float* O, "
    "int B, int Hq, int Hkv, int Lq, int Lkv, int D, int causal, int mask_len)"
)
SHAPE_KEYS = ("B", "Hq", "Hkv", "Lq", "Lkv", "D", "causal", "mask_len")
TENSOR_SHAPES = {
    "Q": ("B", "Hq", "Lq", "D"),
    "K": ("B", "Hkv", "Lkv", "D"),
    "V": ("B", "Hkv", "Lkv", "D"),
    "Mask": ("one", "one", "one", "mask_len"),
    "O": ("B", "Hq", "Lq", "D"),
}
ARGS = [(key, "in") for key in ("Q", "K", "V", "Mask")] + [("O", "out")] + [
    (key, "scalar") for key in SHAPE_KEYS
]
TOLERANCE = {"rtol": 1e-4, "atol": 1e-5}
SEMANTICS = (
    "FP32 pure SDPA over the KV sequence, scale=1/sqrt(D), dropout=0. "
    "Q/K/V/O are contiguous BHLD. causal=1 uses a top-left causal mask. "
    "If Hq differs from Hkv, each consecutive Hq/Hkv query heads share a KV head. "
    "Mask is NULL when mask_len=0, otherwise [1,1,1,Lkv] additive broadcast across B/Hq/Lq."
)


def workload(label, geometry, *, causal=False, masked_keys=0):
    b, hq, hkv, lq, lkv, d = geometry
    return dict(label=label, B=b, Hq=hq, Hkv=hkv, Lq=lq, Lkv=lkv, D=d, one=1,
                causal=int(causal), mask_len=lkv if masked_keys else 0,
                masked_keys=masked_keys, enable_gqa=(hq != hkv))


def get_inputs(rng, shape):
    inputs = {key: rng.standard_normal(tuple(shape[dim] for dim in TENSOR_SHAPES[key]), dtype=np.float32)
              for key in ("Q", "K", "V")}
    mask = np.zeros((1, 1, 1, shape["mask_len"]), dtype=np.float32)
    if shape["masked_keys"]:
        mask[..., -shape["masked_keys"]:] = -np.inf
    inputs["Mask"] = mask
    return inputs


def get_reference(inputs, shape):
    import torch

    torch.set_num_threads(1)
    with torch.inference_mode():
        q, k, v = (torch.from_numpy(inputs[key]) for key in ("Q", "K", "V"))
        mask = torch.from_numpy(inputs["Mask"]) if shape["mask_len"] else None
        output = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=bool(shape["causal"]),
            enable_gqa=shape["enable_gqa"])
        return {"O": output.numpy()}


def FLOPS(shape):
    return 4 * math.prod(shape[key] for key in ("B", "Hq", "Lq", "Lkv", "D"))


def BYTES(shape):
    return 4 * sum(math.prod(shape[key] for key in dims) for dims in TENSOR_SHAPES.values())


def export(task_name, label, geometry, **options):
    shape = workload(label, geometry, **options)
    return {
        "TASK_NAME": task_name, "KERNEL_ENTRY": KERNEL_ENTRY, "PROTOTYPE": PROTOTYPE,
        "ARGS": ARGS, "SHAPE_KEYS": SHAPE_KEYS, "TENSOR_SHAPES": TENSOR_SHAPES,
        "BROADCAST_BUFFERS": ("Mask",) if shape["mask_len"] else (),
        "OPERATOR": "attention", "SEMANTICS": SEMANTICS, "LAYOUT": "row_major",
        "DRIVER_SOURCE": "attention_driver.cpp", "DRIVER_HEADERS": ("allocated_output_driver.h",),
        "BASELINE_ENTRY": "at::scaled_dot_product_attention", "CONTRACT_SOURCE": __file__,
        "ALLOCATES_OUTPUT": True, "START_PREFLIGHT": True,
        "VARIANTS": [shape], "SHAPES": shape, "TOLERANCE": TOLERANCE,
        "get_inputs": get_inputs, "get_reference": get_reference, "FLOPS": FLOPS, "BYTES": BYTES,
    }
