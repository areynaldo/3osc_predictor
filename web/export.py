"""Export the trained hybrid to ONNX for the browser demo.

    python web/export.py out.onnx
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
import model as M
from train import CKPT

torch.backends.mha.set_fastpath_enabled(False)
net = M.Hybrid().eval()
net.load_state_dict(torch.load(CKPT / "hybrid_fresh.pt", map_location="cpu"))
x = torch.zeros(1, M.N_MELS, M.FRAMES)
note = torch.tensor([48])
torch.onnx.export(net, (x, note), sys.argv[1], input_names=["mel", "note"],
                  output_names=["params"], opset_version=17, dynamo=False)
