from src.framework.utils import export_model
from src.scripts import model, input_size

export_model(
    model,
    resource_dir="../../resource",
    relative_load_path="state_dicts/unet_part340.pth",
    export_name_prefix="unet",
    input_size=[1, 3, input_size, input_size],
    output_names=["output"],
    dynamic_bsz=True,
)
