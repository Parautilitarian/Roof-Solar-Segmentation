"""Run on the target machine before training; no package installation or API calls."""
import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

import torch
from common.xla_compat import get_device, optimizer_step
from common.unet_model import UNetWithFCNHead


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=["cpu","cuda","tpu"],default="cpu")
    p.add_argument("--output",default="environment_check.json")
    args=p.parse_args()
    versions=dict(python=platform.python_version(),torch=torch.__version__)
    for package in ("mmsegmentation","mmengine","mmcv","mmcv-lite","torch-xla"):
        try: versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package]="not installed"
    print(json.dumps(versions,indent=2))
    device=get_device(args.device)
    model=UNetWithFCNHead(base_channels=8).to(device)
    from mmseg.models import UNet, FCNHead, EncoderDecoder
    assert isinstance(model.segmentor,EncoderDecoder)
    assert isinstance(model.segmentor.backbone,UNet)
    assert isinstance(model.segmentor.decode_head,FCNHead)
    optimizer=torch.optim.SGD(model.parameters(),lr=.001,momentum=0.0,weight_decay=1e-4,foreach=False)
    x=torch.randn(2,3,32,32).to(device)
    y=torch.zeros(2,32,32,dtype=torch.long).to(device)
    losses=model.compute_loss(x,y)
    losses["loss"].backward()
    for module in (model.encoder,model.segmentor.decode_head,model.segmentor.auxiliary_head):
        assert any(param.grad is not None for param in module.parameters())
    optimizer_step(optimizer)
    result=dict(versions=versions,device=str(device),backend=args.device,
                native_classes=True,forward_backward=True,optimizer="SGD",momentum=0.0,loss=float(losses["loss"].detach().cpu()),
                limitation="Synthetic 32x32 test only; no real-data or 512x512 memory validation")
    Path(args.output).write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
