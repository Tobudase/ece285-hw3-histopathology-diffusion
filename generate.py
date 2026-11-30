"""Sample an EMA checkpoint on its own, without loading any real images."""
import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from diffusion import Diffusion, UNet
from train import amp


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,default=41001)
    parser.add_argument("--steps",type=int,default=50)
    parser.add_argument("--count",type=int,default=16)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--method",choices=("ddpm","ddim"),default="ddim")
    args=parser.parse_args()
    if not 1<=args.count<=16: parser.error("Choose 1 to 16 images per grid.")
    torch.set_num_threads(4)
    device=torch.device(args.device)
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    net=UNet(state["config"]["width"]).to(device,memory_format=torch.channels_last).eval()
    net.load_state_dict(state["ema"])
    schedule=Diffusion(state["config"]["timesteps"],state["config"].get("prediction_type","epsilon")).to(device)
    rng=torch.Generator(device=device).manual_seed(args.seed)
    size=state["config"]["size"]
    noise=torch.randn((args.count,3,size,size),generator=rng,device=device)
    with amp(device):
        images=schedule.sample(net,noise,args.steps,args.method,rng)
    rgb=((images+1)*127.5).round().clamp(0,255)/255
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save_image(rgb,args.output,nrow=4,padding=2,pad_value=1)


if __name__=="__main__":
    main()
