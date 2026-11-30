"""Time-conditioned U-Net, cosine forward process, DDPM and DDIM samplers."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, channels_in, channels_out, time_width):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels_in)
        self.conv1 = nn.Conv2d(channels_in, channels_out, 3, padding=1)
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_width, 2*channels_out))
        self.norm2 = nn.GroupNorm(8, channels_out)
        self.conv2 = nn.Conv2d(channels_out, channels_out, 3, padding=1)
        self.skip = nn.Identity() if channels_in == channels_out else nn.Conv2d(channels_in, channels_out, 1)

    def forward(self, x, embedding):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, bias = self.time(embedding)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + bias
        return self.skip(x) + self.conv2(F.silu(h))


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.qkv = nn.Conv2d(width, width*3, 1)
        self.out = nn.Conv2d(width, width, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, 4, c//4, h*w).transpose(-1,-2)
        q, k, v = (a.contiguous() for a in qkv.unbind(dim=1))
        value = F.scaled_dot_product_attention(q,k,v).transpose(-1,-2).reshape(b,c,h,w)
        return x + self.out(value)


class UNet(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        channels = [width*i for i in (1,2,3,4)]
        frequencies = torch.exp(-math.log(10000)*torch.arange(width//2)/(width//2-1))
        self.register_buffer("frequencies", frequencies)
        self.time = nn.Sequential(nn.Linear(width, 4*width), nn.SiLU(), nn.Linear(4*width, 4*width))
        self.stem = nn.Conv2d(3,width,3,padding=1)
        self.enc = nn.ModuleList()
        self.down = nn.ModuleList()
        self.dec = nn.ModuleList()
        self.up = nn.ModuleList()
        for i,c in enumerate(channels):
            self.enc.append(nn.ModuleList([Block(c,c,4*width), Block(c,c,4*width)]))
            if i < len(channels)-1:
                self.down.append(nn.Conv2d(c,channels[i+1],3,stride=2,padding=1))
        self.mid = Attention(channels[-1])
        for c, lower in zip(reversed(channels[:-1]),reversed(channels[1:])):
            self.up.append(nn.Conv2d(lower,c,3,padding=1))
            self.dec.append(nn.ModuleList([Block(c*2,c,4*width), Block(c,c,4*width)]))
        self.head = nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,3,3,padding=1))

    def forward(self, x, t):
        angle = t.float()[:,None]*self.frequencies
        embedding = self.time(torch.cat((angle.cos(),angle.sin()),dim=1))
        h = self.stem(x)
        skips = []
        for i,blocks in enumerate(self.enc):
            for block in blocks:
                h = block(h,embedding)
            if i < len(self.down):
                skips.append(h)
                h = self.down[i](h)
        h = self.mid(h)
        for up, blocks, skip in zip(self.up,self.dec,reversed(skips)):
            h = up(F.interpolate(h,scale_factor=2,mode="nearest"))
            h = torch.cat((h,skip),dim=1)
            for block in blocks:
                h = block(h,embedding)
        return self.head(h)


class Diffusion(nn.Module):
    def __init__(self, steps=1000, prediction_type="epsilon"):
        super().__init__()
        if prediction_type not in ("epsilon", "v"):
            raise ValueError(f"Unknown prediction target: {prediction_type}")
        self.prediction_type = prediction_type
        self.steps = steps
        grid = torch.arange(steps+1,dtype=torch.float64)/steps
        curve = ((grid+0.008)/1.008*math.pi/2).cos().square()
        beta = (1-curve[1:]/curve[:-1]).clamp(max=.999)
        alpha = 1-beta
        abar = alpha.cumprod(0)
        prev = F.pad(abar[:-1],(1,0),value=1)
        self.register_buffer("abar",abar.float())
        self.register_buffer("post_x0",(beta*prev.sqrt()/(1-abar)).float())
        self.register_buffer("post_xt",((1-prev)*alpha.sqrt()/(1-abar)).float())
        self.register_buffer("post_std",(beta*(1-prev)/(1-abar)).sqrt().float())

    def add_noise(self, x, t, noise):
        a = self.abar[t,None,None,None]
        return a.sqrt()*x + (1-a).sqrt()*noise

    def target(self, clean, t, noise):
        if self.prediction_type == "epsilon":
            return noise
        abar = self.abar[t,None,None,None]
        return abar.sqrt()*noise - (1-abar).sqrt()*clean

    def decode(self, x, output, abar):
        """Map a network prediction to clean RGB and noise in float32."""
        output = output.float()
        signal, sigma = abar.sqrt(), (1-abar).sqrt()
        if self.prediction_type == "v":
            return signal*x - sigma*output, sigma*x + signal*output
        return (x-sigma*output)/signal, output

    @torch.inference_mode()
    def sample(self, model, x, steps=50, method="ddim", generator=None):
        if method not in ("ddim","ddpm") or not 1 <= steps <= self.steps:
            raise ValueError("Invalid sampler or step count")
        if method == "ddpm" and steps != self.steps:
            raise ValueError("Ancestral DDPM uses every training timestep")
        times = torch.linspace(self.steps-1,0,steps).round().int().tolist()
        for i,t in enumerate(times):
            labels = torch.full((len(x),),t,device=x.device,dtype=torch.long)
            output = model(x,labels)
            a = self.abar[t]
            clean, _ = self.decode(x,output,a)
            clean = clean.clamp(-1,1)
            if i == len(times)-1:
                return clean
            if method == "ddpm":
                noise = torch.randn(x.shape,device=x.device,generator=generator)
                x = self.post_x0[t]*clean+self.post_xt[t]*x+self.post_std[t]*noise
            else:
                # Recompute the direction after clipping the predicted clean image.
                eps = (x-a.sqrt()*clean)/(1-a).sqrt()
                prev = self.abar[times[i+1]]
                x = prev.sqrt()*clean+(1-prev).sqrt()*eps
