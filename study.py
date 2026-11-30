"""Run the frozen paired comparison, then re-evaluate the selected model on test."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.utils import save_image
from diffusion import Diffusion,UNet
from evaluate import Evaluator,digest
from train import normalize,write_json

ROOT=Path(__file__).resolve().parent


def adoption(old,new):
    if [r["seed"] for r in old]!=[r["seed"] for r in new]:
        raise ValueError("The two arms must share validation seeds")
    def avg(rows,key): return mean(r[key] for r in rows)
    return dict(color=sum(b["color_w1"]<a["color_w1"] for a,b in zip(old,new))>=2,
                pool3=avg(new,"fid_pool3")<avg(old,"fid_pool3"),
                texture=avg(new,"texture_w1")<=1.10*avg(old,"texture_w1"),
                flat=avg(new,"flat_error")<=avg(old,"flat_error")+.02)


@torch.inference_mode()
def noise_probe(ev,checkpoint,timesteps):
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    net=UNet().to(ev.device,memory_format=torch.channels_last).eval()
    net.load_state_dict(state["ema"])
    schedule=Diffusion(prediction_type=state["config"].get("prediction_type","epsilon")).to(ev.device)
    ids=ev.splits["validation"].cpu().numpy()
    chosen=np.random.default_rng(31253).choice(ids,48,replace=False)
    # Identical CPU-generated noise as the original diagnosis, then move to the GPU.
    result={}
    for t in timesteps:
        rng=torch.Generator().manual_seed(31254)
        measurements=[]
        for ix in np.array_split(chosen,12):
            x0=normalize(ev.images[ix])
            noise=torch.randn(x0.shape,generator=rng).to(ev.device)
            indices=torch.full((len(ix),),t,device=ev.device)
            mixed=schedule.add_noise(x0,indices,noise)
            out=net(mixed,indices)
            raw,_=schedule.decode(mixed,out,schedule.abar[t])
            measurements.append([(raw.abs()>1).float().mean().item(),
                                ((raw.clamp(-1,1)-x0).mean((2,3))).abs().mean().item()*127.5])
        clip,mae=np.mean(measurements,axis=0)
        result[str(t)]={"clip_fraction":float(clip),"mean_rgb_mae":float(mae)}
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("baseline","compare"))
    ap.add_argument("--data",type=Path,default=Path("/work/prepared"))
    ap.add_argument("--baseline",type=Path,default=Path("/work/results"))
    ap.add_argument("--training",type=Path,default=Path("training"))
    ap.add_argument("--out",type=Path,default=Path("evaluation"))
    ap.add_argument("--device",default="cuda")
    args=ap.parse_args()
    torch.set_num_threads(4)
    protocol=json.loads((ROOT/"protocol.json").read_text())
    args.out.mkdir(parents=True,exist_ok=True)
    env=dict(gpu=torch.cuda.get_device_name() if args.device=="cuda" else args.device,
             torch=str(torch.__version__),protocol_sha256=digest(ROOT/"protocol.json"))
    envpath=args.out/"environment.json"
    if envpath.exists() and json.loads(envpath.read_text())!=env:
        raise ValueError("Evaluation device or protocol changed between arms")
    write_json(env,envpath)
    ev=Evaluator(SimpleNamespace(run=args.baseline,output=args.out/"epsilon",device=args.device,
                                 data=args.data,batch=protocol["batch"]))
    if ev.audit["manifest_sha256"]!=protocol["manifest"]: raise ValueError("Unexpected split")
    oldstep=protocol["epsilon_checkpoint"]
    steps=protocol["steps"]
    old=[ev.run(oldstep,steps,"validation",s) for s in protocol["validation_seeds"]]
    if not all(r["prediction_type"]=="epsilon" for r in old): raise ValueError("Wrong baseline")
    oldprobe_path=args.out/"baseline_probe.json"
    if not oldprobe_path.exists():
        write_json(noise_probe(ev,args.baseline/f"ema_{oldstep}.pt",protocol["noise_probe_timesteps"]),oldprobe_path)
    visrng=np.random.default_rng(28503)
    for split in ("validation",):
        idx=visrng.choice(ev.splits[split].cpu().numpy(),16,replace=False)
        save_image(ev.images[idx].float()/255,args.out/"real_validation.png",nrow=4,padding=2,pad_value=1)
    if args.phase=="baseline":
        write_json(old,args.out/"baseline.json")
        return
    if not (args.training/"complete.json").exists(): raise ValueError("Incomplete velocity training")
    ev.root=args.training
    ev.out=args.out/"v"
    candidates=[ev.run(k,steps,"validation",protocol["selection_seed"]) for k in protocol["checkpoints"]]
    best=min(candidates,key=lambda r:r["fid_ignite"])["checkpoint"]
    new=[ev.run(best,steps,"validation",s) for s in protocol["validation_seeds"]]
    if not all(r["prediction_type"]=="v" for r in new): raise ValueError("Wrong candidate")
    probe=noise_probe(ev,args.training/f"ema_{best}.pt",protocol["noise_probe_timesteps"])
    gates=adoption(old,new)
    selected="v" if all(gates.values()) else "epsilon"
    decision=dict(selection_seed=protocol["selection_seed"],baseline=old,velocity=new,candidates=candidates,
                  velocity_checkpoint=best,gates=gates,selected=selected,old_probe=json.loads(oldprobe_path.read_text()),
                  new_probe=probe,protocol_sha256=env["protocol_sha256"])
    write_json(decision,args.out/"decision.json")
    print("Frozen selection",selected,best,gates,flush=True)
    if selected=="epsilon": ev.root=args.baseline; ev.out=args.out/"epsilon"
    final_step=best if selected=="v" else oldstep
    tests=[ev.run(final_step,steps,"test",s) for s in protocol["test_seeds"]]
    write_json(dict(selected=selected,step=final_step,test=tests),args.out/"test.json")


if __name__=="__main__":
    main()
