"""Factor the first DDIM transition into its per-channel means and spatial residuals."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from diffusion import UNet,Diffusion
from descriptors import describe,descriptor_summary
from torchvision.utils import save_image


@torch.inference_mode()
def draw(net,diff,start,train_rgb,mode):
    x=start.clone()
    times=torch.linspace(999,0,50).round().int().tolist()
    traj={}
    for i,t in enumerate(times):
        labels=torch.full((len(x),),t,dtype=torch.long)
        a=diff.abar[t]
        clean,_=diff.decode(x,net(x,labels),a)
        clean=clean.clamp(-1,1)
        if i in (0,1,5,15,49):
            traj[str(t)]=((clean.mean((2,3))+1)*127.5).numpy()
        if i==len(times)-1: return clean,traj
        prev=diff.abar[times[i+1]]
        beta=(1-prev).sqrt()/(1-a).sqrt()
        # DDIM's next latent is linear in the clipped clean estimate.
        # Apply the chosen DC/AC intervention to that *latent*, with no second clip.
        coefficient=prev.sqrt()-beta*a.sqrt()
        x=beta*x+coefficient*clean
        if i==0:
            dc=clean.mean((2,3),keepdim=True)
            if mode=="replace_mean":
                x=x+coefficient*(train_rgb-dc)
            elif mode=="remove_spatial":
                x=x-coefficient*(clean-dc)
    raise AssertionError("Unreachable")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("checkpoint",type=Path)
    ap.add_argument("data",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    model=UNet().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(state["ema"])
    diff=Diffusion(prediction_type=state["config"].get("prediction_type","epsilon"))
    with (args.data/"manifest.csv").open() as stream: rows=list(csv.DictReader(stream))
    data=np.load(args.data/"images.npy",mmap_mode="r")
    train=[int(r["index"]) for r in rows if r["split"]=="train"]
    mean_rgb=sum(data[ix].sum(axis=(0,1,2),dtype=np.float64) for ix in np.array_split(train,32))/(len(train)*128*128)
    train_rgb=torch.tensor(mean_rgb/127.5-1,dtype=torch.float32).reshape(1,3,1,1)
    val=[int(r["index"]) for r in rows if r["split"]=="validation"]
    val=np.random.default_rng(31255).choice(val,24,replace=False)
    reference=describe(torch.tensor(data[val]).permute(0,3,1,2).float()/255)
    noise=torch.randn((24,3,128,128),generator=torch.Generator().manual_seed(31255))
    outcome={}
    for mode in ("original","replace_mean","remove_spatial"):
        draws=[];stages={}
        for x in noise.split(4):
            images,trajectory=draw(model,diff,x,train_rgb,mode)
            draws.append(images)
            for t,v in trajectory.items(): stages.setdefault(t,[]).append(v)
        rgb=((torch.cat(draws)+1)*127.5).round()/255
        outcome[mode]=dict(**descriptor_summary(reference,describe(rgb)),
                           trajectory_rgb={t:np.concatenate(v).mean(0).tolist() for t,v in stages.items()},
                           per_image_trajectory_rgb={t:np.concatenate(v).tolist() for t,v in stages.items()})
        save_image(rgb[:16],args.out/(mode+".png"),nrow=4,padding=2,pad_value=1)
        (args.out/"results.json").write_text(json.dumps(outcome,indent=2)+"\n")
        print(mode,outcome[mode]["cyan_generated"],outcome[mode]["generated_rgb"],flush=True)


if __name__=="__main__": main()
