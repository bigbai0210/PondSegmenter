import os
from typing import List

import torch
from torch.nn import Module


def export_model(
    model: Module,
    resource_dir: str,
    relative_load_path: str,
    export_name_prefix: str,
    input_size: [int, int, int, int],
    output_names: List[str],
    input_names=("input",),
    dynamic_bsz: bool = False,
):
    # load state dict
    path = os.path.join(resource_dir, relative_load_path)
    model_state_dict = torch.load(path, map_location=torch.device("cpu"))["model"]
    load_res = model.load_state_dict(model_state_dict, strict=False)
    print(load_res)

    # generate export path
    export_name_template = export_name_prefix + "_{suffix}.{ext}"
    if dynamic_bsz:
        input_size[0] = "n"
    suffix = "_".join([str(_) for _ in input_size])
    input_size[0] = 1

    # onnx export
    onnx_dir = os.path.join(resource_dir, "onnx/")
    os.makedirs(onnx_dir, exist_ok=True)
    model.eval()
    torch.onnx.export(
        model=model,
        args=torch.randn(input_size),
        f=os.path.join(
            onnx_dir, export_name_template.format(suffix=suffix, ext="onnx")
        ),
        keep_initializers_as_inputs=False,
        input_names=list(input_names),
        output_names=list(output_names),
        opset_version=11,
        verbose=False,
        dynamic_axes={"input": {0: "bsz"}} if dynamic_bsz else None,
    )
