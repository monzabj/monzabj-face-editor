# recorte de la cara como lo esperan las dos herramientas (misma cuenta que align_img, sin sus conversiones viejas)
import numpy as np, cv2
def alinear(im,p5,L,lado=224,factor=102.):
    H,W=im.shape[:2]; p=p5.astype(float).copy(); p[:,1]=H-1-p[:,1]; n=len(p); A=np.zeros((2*n,8)); A[::2,:3]=L; A[::2,3]=1; A[1::2,4:7]=L; A[1::2,7]=1; k=np.linalg.lstsq(A,p.reshape(-1),rcond=None)[0]; s=factor/((np.linalg.norm(k[:3])+np.linalg.norm(k[4:7]))/2); tx,ty=k[3],H-1-k[7]
    M=np.array([[s,0,lado/2-tx*s],[0,s,lado/2-ty*s]]); return cv2.warpAffine(im,M,(lado,lado),flags=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE) if s>=1 else achicar(im,M,lado,s),M
def achicar(im,M,lado,s):
    im=cv2.GaussianBlur(im,(0,0),max(.35/s,.01)); return cv2.warpAffine(im,M,(lado,lado),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def pasar(M,p): return np.asarray(p,float)@M[:,:2].T+M[:,2]
def lm5(mat): L=mat["lm"]; i=np.array([31,37,40,43,46,49,55])-1; return np.stack([L[i[0]],L[i[[1,2]]].mean(0),L[i[[3,4]]].mean(0),L[i[5]],L[i[6]]])[[1,2,0,3,4]]
