import torch, numpy as np
from dib import dibujar
class RasterizeGLContext:
    def __init__(s,device=None): pass
RasterizeCudaContext=RasterizeGLContext
def rasterize(ctx,pos,tri,resolution,ranges=None):
    H,W=resolution; o=[]; F=tri.detach().cpu().numpy().astype("i4")
    for p in pos:
        w=p[:,3]; q=(p[:,:3]/w[:,None]).detach().cpu().numpy().astype("f8"); X,Y=(q[:,0]+1)/2*W,(q[:,1]+1)/2*H; I,D,B=dibujar(X,Y,q[:,2],F,W,H); I=torch.from_numpy(I).long().to(p.device); B=torch.from_numpy(B).to(p.device); m=I>=0; iw=(1/w)[tri.long()[I.clamp(min=0)]]; B=B*iw; B=B/B.sum(-1,keepdim=True).clamp(min=1e-12); o.append(torch.stack([B[...,0]*m,B[...,1]*m,torch.from_numpy(np.where(D<1e29,D,0)).to(p.device),(I+1).float()],-1))
    r=torch.stack(o); return r,torch.zeros_like(r)
def interpolate(attr,rast,tri,rast_db=None,diff_attrs=None):
    if attr.dim()==2: attr=attr[None]
    I=(rast[...,3].long()-1); m=(I>=0)[...,None]; T=tri.long()[I.clamp(min=0)]; o=[]
    for k in range(rast.shape[0]): a=attr[min(k,attr.shape[0]-1)][T[k]]; u,v=rast[k,...,0:1],rast[k,...,1:2]; o.append((a[...,0,:]*u+a[...,1,:]*v+a[...,2,:]*(1-u-v))*m[k])
    o=torch.stack(o); return o,torch.zeros_like(o)
def texture(tex,uv,uv_da=None,filter_mode="linear"): return torch.nn.functional.grid_sample(tex.permute(0,3,1,2).expand(uv.shape[0],-1,-1,-1),uv*2-1,mode="bilinear",padding_mode="border",align_corners=False).permute(0,2,3,1)
