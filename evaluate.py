"""Select on validation, freeze the sampler, then evaluate three held-out seed draws."""
import hashlib
import json
import time

from descriptors import describe, descriptor_summary
from pathlib import Path

import numpy as np
import torch
from ignite.metrics import FID, InceptionScore
from ignite.metrics.gan.utils import InceptionModel
from pytorch_fid.inception import InceptionV3
from torch import nn
from torch.nn import functional as F
from torchvision.utils import save_image

from diffusion import Diffusion, UNet
from train import amp, read_data, write_json

VAL_SEED = 31001
TEST_SEEDS = (41001, 41002, 41003)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def thin_fid(real, fake):
    """Compute the same empirical Gaussian FID via the centered sample cross-Gram SVD."""
    x,y=real.double(),fake.double()
    mean_gap=(x.mean(0)-y.mean(0)).square().sum()
    x=(x-x.mean(0))/(len(x)-1)**.5
    y=(y-y.mean(0))/(len(y)-1)**.5
    cross=torch.linalg.svdvals(x@y.T).sum()
    return (mean_gap+x.square().sum()+y.square().sum()-2*cross).item()


def scores(real, fake):
    fid=FID(num_features=real.shape[1],feature_extractor=nn.Identity())
    ins=InceptionScore(num_features=fake.shape[1],feature_extractor=nn.Identity())
    fid.update((fake,real))
    ins.update(fake)
    value=float(fid.compute())
    check=thin_fid(real,fake)
    if not np.isclose(value,check,rtol=3e-4,atol=1e-6):
        raise ValueError(f"FID disagreement: Ignite {value}, independent {check}")
    return value,float(ins.compute())


class Evaluator:
    def __init__(self,args):
        self.root=args.run
        self.out=args.output
        self.out.mkdir(parents=True,exist_ok=True)
        self.device=torch.device(args.device)
        self.images,self.splits,self.audit=read_data(args.data,self.device)
        self.extract=InceptionModel(return_features=False,device=self.device).eval()
        self.pool=InceptionV3(output_blocks=(3,)).to(self.device).eval()
        self.diff=Diffusion().to(self.device)
        self.net=UNet().to(self.device,memory_format=torch.channels_last).eval()
        self.real={}
        self.batch=args.batch
        self.checkpoint=None
        self.real_descriptors={}

    def features(self,imgs,pool):
        resized=F.interpolate(imgs,(299,299),mode="bilinear",align_corners=False,antialias=True)
        mean=imgs.new_tensor([.485,.456,.406])[None,:,None,None]
        std=imgs.new_tensor([.229,.224,.225])[None,:,None,None]
        prob=self.extract((resized-mean)/std).cpu()
        if not torch.allclose(prob.sum(1),torch.ones(len(prob)),atol=2e-5):
            raise ValueError("Invalid Inception probabilities")
        pooled=self.pool(imgs)[0].flatten(1).cpu() if pool else None
        return prob,pooled

    @torch.inference_mode()
    def run(self,step,steps,split,seed):
        cp=self.root/f"ema_{step}.pt"
        ckhash=digest(cp)
        name=f"{split}_ck{step}_ddim{steps}_seed{seed}"
        directory=self.out/name
        directory.mkdir(parents=True,exist_ok=True)
        metric_path=directory/"metrics.json"
        if metric_path.exists():
            result=json.loads(metric_path.read_text())
            if result["checkpoint_sha256"]!=ckhash or result["manifest"]!=self.audit["manifest_sha256"]:
                raise ValueError("Cannot reuse metrics from another dataset or checkpoint")
            return result
        if self.checkpoint!=ckhash:
            state=torch.load(cp,map_location="cpu",weights_only=True)
            if state["step"]!=step or state["config"]["manifest"]!=self.audit["manifest_sha256"]:
                raise ValueError("Mismatched checkpoint")
            self.kind=state["config"].get("prediction_type","epsilon")
            self.diff=Diffusion(prediction_type=self.kind).to(self.device)
            self.net.load_state_dict(state["ema"])
            self.checkpoint=ckhash
        ids=self.splits[split]
        use_pool=True
        if split not in self.real:
            p,f,descriptors=[],[],[]
            for chunk in ids.split(self.batch):
                rgb=self.images[chunk].float()/255
                descriptors.append(describe(rgb))
                probs,pooled=self.features(rgb,use_pool)
                p.append(probs)
                if use_pool: f.append(pooled)
            self.real_descriptors[split]=np.concatenate(descriptors)
            self.real[split]=(torch.cat(p),torch.cat(f) if use_pool else None)
        rng=torch.Generator(device=self.device).manual_seed(seed)
        elapsed=0.
        descriptors=[]
        p,f=[],[]
        for i,chunk in enumerate(ids.split(self.batch)):
            x=torch.randn((len(chunk),3,128,128),generator=rng,device=self.device)
            if self.device.type=="cuda": torch.cuda.synchronize()
            start=time.perf_counter()
            with amp(self.device):
                generated=self.diff.sample(self.net,x,steps)
            if self.device.type=="cuda": torch.cuda.synchronize()
            if i>0: elapsed+=time.perf_counter()-start
            rgb=((generated+1)*127.5).clamp(0,255).round()/255
            if not torch.isfinite(rgb).all(): raise ValueError("Nonfinite sample")
            descriptors.append(describe(rgb))
            if i==0:
                save_image(rgb[:16],directory/"generated.png",nrow=4,padding=2,pad_value=1)
            probs,pooled=self.features(rgb,use_pool)
            p.append(probs)
            if use_pool: f.append(pooled)
        real,real_pool=self.real[split]
        p=torch.cat(p)
        fid,ins=scores(real,p)
        descriptors=np.concatenate(descriptors)
        paired_real=self.real_descriptors[split]
        np.savez_compressed(directory/"descriptors.npz",real=paired_real,generated=descriptors)
        record=dict(prediction_type=self.kind,**descriptor_summary(paired_real,descriptors),split=split,checkpoint=step,sampler_steps=steps,seed=seed,
                    n_real=len(ids),n_generated=len(p),fid_ignite=fid,is_generated=ins,
                    seconds_per_image=elapsed/(len(ids)-self.batch),checkpoint_sha256=ckhash,
                    manifest=self.audit["manifest_sha256"])
        if use_pool:
            generated_pool=torch.cat(f)
            record["fid_pool3"]=thin_fid(real_pool,generated_pool)
            np.savez_compressed(directory/"pool3.npz",real=real_pool.numpy(),fake=generated_pool.numpy())
        if not all(np.isfinite(v) for v in (ins,fid,record.get("fid_pool3",0))):
            raise ValueError("Nonfinite metrics")
        np.savez_compressed(directory/"probabilities.npz",real=real.numpy(),fake=p.numpy())
        write_json(record,metric_path)
        print(record,flush=True)
        return record

