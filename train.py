"""Train on the frozen split and checkpoint optimizer, RNG, and EMA weights."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from diffusion import Diffusion, UNet

SEED = 28503
MILESTONES = (5000, 10000, 15000, 20000)


def atomic_save(value, path):
    temp = path.with_suffix(".part")
    torch.save(value, temp)
    os.replace(temp,path)


def write_json(value, path):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,indent=2)+"\n")
    os.replace(temp,path)


def read_data(folder,device):
    audit = json.loads((folder/"audit.json").read_text())
    for filename,key in [("manifest.csv","manifest_sha256"),("images.npy","images_sha256")]:
        with (folder/filename).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != audit[key]:
                raise ValueError(f"Data checksum mismatch: {filename}")
    with (folder/"manifest.csv").open() as f:
        rows=list(csv.DictReader(f))
    imgs = torch.from_numpy(np.load(folder/"images.npy")).permute(0,3,1,2).to(device)
    if len(imgs)!=len(rows) or imgs.shape[1:]!=(3,128,128):
        raise ValueError("Unexpected data shape")
    splits={s:torch.tensor([int(r["index"]) for r in rows if r["split"]==s],device=device)
            for s in ["train","validation","test"]}
    return imgs,splits,audit


def normalize(x):
    return x.float().div(127.5).sub(1)


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=device.type=="cuda" and torch.cuda.is_bf16_supported())


@torch.no_grad()
def validation(net,schedule,images,indices,device):
    rng=torch.Generator(device=device).manual_seed(SEED+1)
    net.eval()
    total=0
    for idx in indices.split(16):
        clean=normalize(images[idx])
        t=torch.randint(schedule.steps,(len(idx),),device=device,generator=rng)
        noise=torch.randn(clean.shape,device=device,generator=rng)
        with amp(device):
            pred=net(schedule.add_noise(clean,t,noise),t)
        total += F.mse_loss(pred.float(),schedule.target(clean,t,noise)).item()*len(idx)
    return total/len(indices)


def run(args):
    dest=args.output
    dest.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    images,splits,audit=read_data(args.data,device)
    ids=splits["train"]
    net=UNet().to(device,memory_format=torch.channels_last)
    initial=getattr(args,"init_ema",None)
    weighting=getattr(args,"weighting","uniform")
    if weighting!="uniform" and (initial is None or args.prediction_type!="v"):
        raise ValueError("The morphology comparison requires an existing velocity checkpoint")
    if initial is not None:
        state=torch.load(initial,map_location="cpu",weights_only=True)
        if state["config"]["manifest"]!=audit["manifest_sha256"] or state["config"].get("prediction_type")!=args.prediction_type:
            raise ValueError("Incompatible initial EMA")
        net.load_state_dict(state["ema"])
        del state
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=0.,fused=device.type=="cuda")
    schedule=Diffusion(prediction_type=args.prediction_type).to(device)
    rng=torch.Generator(device=device).manual_seed(SEED+2 if initial is None else 32004)
    # P2 weights the noise residual by (1 + SNR)^-1. In velocity units
    # the squared noise residual adds a factor of alpha_bar.
    p2=schedule.abar*(1-schedule.abar)
    p2=p2/p2.mean()
    config=dict(prediction_type=args.prediction_type,seed=SEED,width=64,size=128,timesteps=1000,lr=.0002,batch=64,
                microbatch=args.microbatch,ema=.999,manifest=audit["manifest_sha256"],
                params=sum(p.numel() for p in net.parameters()),device=str(device),
                hardware=torch.cuda.get_device_name() if device.type=="cuda" else str(device),
                torch=str(torch.__version__))
    if initial is not None:
        with initial.open("rb") as stream:
            config.update(initial_ema_sha256=hashlib.file_digest(stream,"sha256").hexdigest(),
                          weighting=weighting,draw_seed=32004)
    if 64 % args.microbatch: raise ValueError("microbatch must divide 64")
    history=[]
    step=0
    elapsed=0.
    latest=dest/"last.pt"
    if latest.exists():
        previous=torch.load(latest,map_location="cpu",weights_only=True)
        previous["config"].setdefault("prediction_type","epsilon")
        if previous["config"]!=config: raise ValueError("Incompatible checkpoint configuration")
        step=previous["step"]
        history=previous["history"]
        elapsed=previous["seconds"]
        net.load_state_dict(previous["net"])
        avg.load_state_dict(previous["ema"])
        opt.load_state_dict(previous["optimizer"])
        rng.set_state(previous["rng"])
        del previous
    write_json(config,dest/"config.json")
    loss_sum=torch.zeros((),device=device)
    samples=0
    begin=time.monotonic()
    for step in range(step+1,args.steps+1):
        net.train()
        opt.zero_grad(set_to_none=True)
        indices=ids[torch.randint(len(ids),(64,),device=device,generator=rng)]
        for sub in indices.split(args.microbatch):
            clean=normalize(images[sub])
            for axis in (2,3):
                flip=torch.rand((len(sub),1,1,1),device=device,generator=rng)<.5
                clean=torch.where(flip,clean.flip([axis]),clean)
            noise=torch.randn(clean.shape,device=device,generator=rng)
            t=torch.randint(1000,(len(sub),),device=device,generator=rng)
            with amp(device):
                pred=net(schedule.add_noise(clean,t,noise),t)
                target=schedule.target(clean,t,noise)
                if weighting=="p2":
                    per_image=(pred.float()-target).square().mean((1,2,3))
                    loss=(p2[t]*per_image).mean()
                else:
                    loss=F.mse_loss(pred.float(),target)
            (loss*(len(sub)/64)).backward()
            loss_sum+=loss.detach()*len(sub)
            samples+=len(sub)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()),.001)
        if step%50==0 or step==args.steps:
            mse=loss_sum.item()/samples
            if not math.isfinite(mse): raise ValueError("Non-finite training loss")
            entry=dict(step=step,train=mse,seconds=elapsed+time.monotonic()-begin)
            if step%500==0 or step==args.steps:
                entry["validation"]=validation(avg,schedule,images,splits["validation"],device)
            history.append(entry)
            write_json(history,dest/"history.json")
            print(entry,flush=True)
            loss_sum.zero_()
            samples=0
        if step%500==0 or step==args.steps:
            if step in MILESTONES or (initial is not None and step==args.steps):
                atomic_save(dict(config=config,step=step,ema=avg.state_dict()),dest/f"ema_{step}.pt")
            atomic_save(dict(config=config,step=step,net=net.state_dict(),ema=avg.state_dict(),
                             optimizer=opt.state_dict(),rng=rng.get_state(),history=history,
                             seconds=elapsed+time.monotonic()-begin),latest)
    if step==20000:
        write_json(dict(step=step,manifest=config["manifest"]),dest/"complete.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("prepared"))
    parser.add_argument("--output",type=Path,default=Path("results"))
    parser.add_argument("--steps",type=int,default=20000)
    parser.add_argument("--microbatch",type=int,default=16)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--prediction-type",choices=("epsilon","v"),default="epsilon")
    parser.add_argument("--init-ema",type=Path)
    parser.add_argument("--weighting",choices=("uniform","p2"),default="uniform")
    run(parser.parse_args())
