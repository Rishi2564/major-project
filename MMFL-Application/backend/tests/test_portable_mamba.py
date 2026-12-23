import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from Model.mamba_compat import Mamba


def test_saved_mamba_parameter_layout_runs_on_cpu():
    checkpoint = torch.load(
        "RESULT/TADPOLE/AD_CN_SMCI/Model_Weights/fold_01_best.pth",
        map_location="cpu", weights_only=False,
    )["model_state_dict"]
    prefix = "M_SSNs_Encoder.mamba_1."
    state = {key.removeprefix(prefix): value for key, value in checkpoint.items() if key.startswith(prefix)}
    block = Mamba(d_model=32, d_state=64, d_conv=4, expand=2)
    block.load_state_dict(state, strict=True)
    with torch.no_grad():
        output = block(torch.randn(3, 5, 32))
    assert output.shape == (3, 5, 32)
    assert torch.isfinite(output).all()
