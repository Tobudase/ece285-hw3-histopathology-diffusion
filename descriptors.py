"""Distribution checks in the original 8-bit color and luminance scales."""
import numpy as np
import torch
from torch.nn import functional as F


def describe(rgb01):
    pixels=(rgb01*255).round().float()
    means=pixels.mean((2,3))
    red,green,blue=means.unbind(1)
    columns=[red,green,blue,red-green,blue-green]
    gray=(pixels*pixels.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    for scale in (1,2,4):
        y=F.avg_pool2d(gray,scale)
        horizontal=y.diff(dim=3).abs().mean((1,2,3))
        vertical=y.diff(dim=2).abs().mean((1,2,3))
        columns.append((horizontal+vertical)*.5)
    columns.append(pixels.std((2,3),unbiased=False).mean(1))
    return torch.stack(columns,dim=1).cpu().numpy()


def descriptor_summary(real,generated):
    if real.shape!=generated.shape or real.shape[1]!=9:
        raise ValueError("Descriptors require matched real and generated samples")
    w1=np.abs(np.sort(real,axis=0)-np.sort(generated,axis=0)).mean(axis=0,dtype=np.float64)
    flat_real=float((real[:,8]<10).mean())
    flat_fake=float((generated[:,8]<10).mean())
    def cyan(x): return int(((x[:,1]>x[:,0]+10)&(x[:,2]>x[:,0]+10)).sum())
    return dict(color_w1=float(w1[:5].mean()),texture_w1=float(w1[5:8].mean()),
                color_w1_axes=w1[:5].tolist(), texture_w1_scales=w1[5:8].tolist(),
                cyan_real=cyan(real),cyan_generated=cyan(generated),flat_real=flat_real,
                flat_generated=flat_fake,flat_error=abs(flat_fake-flat_real),
                real_rgb=real[:,:3].mean(0).tolist(),generated_rgb=generated[:,:3].mean(0).tolist(),
                real_rgb_quantiles=np.quantile(real[:,:3],[.1,.5,.9],axis=0).tolist(),
                generated_rgb_quantiles=np.quantile(generated[:,:3],[.1,.5,.9],axis=0).tolist())
