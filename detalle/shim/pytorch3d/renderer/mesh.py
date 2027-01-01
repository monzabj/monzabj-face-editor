import torch
from dib import dibujar
def rasterize_meshes(m,image_size,**k):
    # en pytorch3d +x va a la izquierda y +y arriba
    H,W=(image_size,image_size) if isinstance(image_size,int) else image_size; P,Z,B=[],[],[]; n=0
    for v,f in zip(m.v,m.f):
        q=v.detach().cpu().numpy().astype("f8"); I,D,b=dibujar((1-q[:,0])/2*W,(1-q[:,1])/2*H,q[:,2],f.cpu().numpy().astype("i4"),W,H); I=torch.from_numpy(I).long().to(v.device); P.append(torch.where(I>=0,I+n,I)); Z.append(torch.from_numpy(D).to(v.device)); B.append(torch.from_numpy(b).to(v.device)); n+=len(f)
    return torch.stack(P)[...,None],torch.stack(Z)[...,None],torch.stack(B)[...,None,:],None
