"""Dibujador chico en CPU: que triangulo se ve en cada pixel y sus coordenadas."""
import numpy as np, numba as nb
@nb.njit(cache=False,fastmath=True)
def dibujar(X,Y,Z,F,W,H):
    I=np.full((H,W),-1,np.int32); D=np.full((H,W),1e30,np.float32); B=np.zeros((H,W,3),np.float32)
    for t in range(F.shape[0]):
        a,b,c=F[t]; xa,ya,xb,yb,xc,yc=X[a],Y[a],X[b],Y[b],X[c],Y[c]; ar=(xb-xa)*(yc-ya)-(xc-xa)*(yb-ya)
        if abs(ar)<1e-12: continue
        x0=max(int(np.ceil(min(xa,xb,xc)-.5)),0); x1=min(int(np.floor(max(xa,xb,xc)-.5)),W-1); y0=max(int(np.ceil(min(ya,yb,yc)-.5)),0); y1=min(int(np.floor(max(ya,yb,yc)-.5)),H-1)
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                px,py=x+.5,y+.5; w0=((xb-px)*(yc-py)-(xc-px)*(yb-py))/ar; w1=((xc-px)*(ya-py)-(xa-px)*(yc-py))/ar; w2=1-w0-w1
                if w0<-1e-6 or w1<-1e-6 or w2<-1e-6: continue
                z=w0*Z[a]+w1*Z[b]+w2*Z[c]
                if z<D[y,x]: D[y,x]=z; I[y,x]=t; B[y,x,0]=w0; B[y,x,1]=w1; B[y,x,2]=w2
    return I,D,B
