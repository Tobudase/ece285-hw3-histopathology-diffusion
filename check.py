"""Numerical regression checks before allocating a long training run."""
import torch
from diffusion import Diffusion, UNet

torch.set_num_threads(2)
torch.manual_seed(47)
diff=Diffusion()
x=torch.rand((2,3,32,32))*2-1
noise=torch.randn_like(x)
times=torch.tensor([2,567])
xt=diff.add_noise(x,times,noise)
a=diff.abar[times,None,None,None]
torch.testing.assert_close((xt-(1-a).sqrt()*noise)/a.sqrt(),x,atol=1e-6,rtol=1e-5)
net=UNet(width=16)
opt=torch.optim.Adam(net.parameters(),lr=.001)
for i in range(36):
    loss=(net(xt,times)-noise).square().mean()
    if i==0: initial=loss.item()
    opt.zero_grad()
    loss.backward()
    opt.step()
assert loss.item()<initial*.6,(initial,loss.item())
small=Diffusion(8)
for method,steps in [("ddpm",8),("ddim",4)]:
    output=small.sample(net,noise,steps,method,torch.Generator().manual_seed(47))
    assert output.shape==x.shape and output.isfinite().all() and output.abs().max()<=1
    if method=="ddim":
        assert torch.equal(output,small.sample(net,noise,steps,method))
assert small.post_std[0]==0
print("Noise inversion, fixed-batch fit, two samplers, deterministic DDIM, and terminal variance passed.",initial,loss.item())

velocity = Diffusion(prediction_type="v")
for index in (0, 499, 979, 999):
    t = torch.full((len(x),), index)
    mixed = velocity.add_noise(x,t,noise)
    v = velocity.target(x,t,noise)
    recovered, recovered_eps = velocity.decode(mixed,v,velocity.abar[index])
    torch.testing.assert_close(recovered,x,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(recovered_eps,noise,atol=1e-6,rtol=1e-5)
for method, steps in (("ddpm",8),("ddim",4)):
    result=Diffusion(8,"v").sample(net,noise,steps,method,torch.Generator().manual_seed(47))
    assert result.shape==x.shape and result.isfinite().all() and result.abs().max()<=1
print("Velocity rotation, inverse, both samplers and high-noise endpoints passed.")

torch.manual_seed(47)
vnet=UNet(width=16)
vopt=torch.optim.Adam(vnet.parameters(),lr=.001)
vtarget=velocity.target(x,times,noise)
for iteration in range(36):
    vloss=(vnet(xt,times)-vtarget).square().mean()
    if iteration==0: vstart=vloss.item()
    vopt.zero_grad()
    vloss.backward()
    vopt.step()
assert vloss.item()<.6*vstart
print("Fixed-batch velocity loss decreased",vstart,vloss.item())
