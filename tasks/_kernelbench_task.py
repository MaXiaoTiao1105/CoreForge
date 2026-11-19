"""Reference-only adapters for three frozen KernelBench L1 CPU pilots.

Official Model/get_inputs stay unchanged in kernelbench/. No candidate or search ABI.
The inventory is the canonical shape, state, provenance and resource contract.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"


def export(task_name, problem_id, operator):
    inventory = json.loads((ROOT / "doc/kernelbench_l1_inventory.json").read_text())
    entry = next(t for t in inventory["tasks"] if t["id"] == problem_id)
    source = ROOT / "tasks/kernelbench" / Path(entry["source"]["path"]).name
    if hashlib.sha256(source.read_bytes()).hexdigest() != entry["source"]["sha256"]:
        raise ValueError("frozen KernelBench source hash mismatch")
    spec = importlib.util.spec_from_file_location(f"kernelbench_l1_{problem_id}", source)
    specs = {row["name"]: row for row in entry["inputs"] + entry["model_state"]}
    state_names = [row["name"] for row in entry["model_state"]]
    shape = {"label": f"kernelbench_l1_{problem_id:02d}",
             "input_shapes": {row["name"]: row["shape"] for row in entry["inputs"]},
             "output_shape": entry["output"]["shape"]}

    def official():
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def check_shape(variant):
        if variant != shape:
            raise ValueError("KernelBench pilot geometry is frozen; resizing is not allowed")

    def make_case(seed):
        import torch
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("KernelBench pilots require default float32")
        module = official()
        # Local CPU RNG: preserve caller RNG and default device, never touch CUDA.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(int(seed))
            model = module.Model(*module.get_init_inputs())
            values = module.get_inputs()
        arrays = {row["name"]: value.detach().numpy()
                  for row, value in zip(entry["inputs"], values)}
        arrays.update({key: value.detach().numpy() for key, value in model.state_dict().items()})
        return arrays

    def get_inputs(rng, variant):
        check_shape(variant)
        return make_case(int(rng.integers(0, 2**32, dtype=np.uint64)))

    def prepare_reference(inputs, variant):
        import torch
        check_shape(variant)
        if set(inputs) != set(specs):
            raise ValueError("input/model-state keys differ from frozen contract")
        for key, row in specs.items():
            value = inputs[key]
            if value.dtype != np.float32 or list(value.shape) != row["shape"] or not value.flags.c_contiguous:
                raise ValueError(f"invalid FP32 contiguous tensor: {key}")
        module = official()
        # Rebuilding the module must not consume the caller's random stream.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            model = module.Model(*module.get_init_inputs())
        state = {key: torch.from_numpy(inputs[key]) for key in state_names}
        model.load_state_dict(state, strict=True, assign=True)
        values = [torch.from_numpy(inputs[row["name"]]) for row in entry["inputs"]]
        # Keep training=True; these three forwards do not update parameters/buffers.
        def forward():
            with torch.no_grad():
                return model(*values)
        return forward

    def get_reference(inputs, variant):
        output = prepare_reference(inputs, variant)()
        if list(output.shape) != entry["output"]["shape"]:
            raise ValueError("reference output shape mismatch")
        return {"output": output.numpy()}

    return dict(TASK_NAME=task_name, OPERATOR=operator, REFERENCE_ONLY=True,
                UPSTREAM_COMMIT=COMMIT, UPSTREAM=entry["source"],
                INPUT_SPECS=entry["inputs"], MODEL_STATE=entry["model_state"],
                OUTPUT_SPEC=entry["output"], SEMANTICS=entry["source_contract"]["forward_body"],
                TOLERANCE={"rtol": 1e-4, "atol": 1e-4}, LAYOUT="row_major",
                STATE_MUTATES=False, VARIANTS=[shape], SHAPES=shape,
                RESOURCES=entry["resources"], make_case=make_case, get_inputs=get_inputs,
                prepare_reference=prepare_reference, get_reference=get_reference)
