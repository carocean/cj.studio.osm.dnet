"""Network-tier neuron: AdEx + subthreshold/spike adaptation w + SK-like current driven by a spike-Ca pool.
I_SK = gSK * ca^n/(ca^n+K^n) * (V-EK); ca jumps by 1 per spike, decays with tau_ca.
Units: mV, ms, nA, uS, nF."""
import numpy as np
NAMES=('C','VT','DT','Vr','a1','tw1','b1','gSK','tca','K','n')
GL=1/47.;EL=-69.4;VPK=0.;REF=1.;EK=-90.
def run(p,I,T=300.,dt=0.05,Iext=None):
 C,VT,DT,Vr,a1,tw1,b1,gSK,tca,K,n=p;I=np.atleast_1d(np.asarray(I,float))
 V=np.full(len(I),EL);w1=np.zeros(len(I));ca=np.zeros(len(I));ref=np.zeros(len(I));sp=[[] for _ in I]
 dca=np.exp(-dt/tca)
 for k in range(int(T/dt)):
  t=k*dt;act=ref<=0
  ex=GL*DT*np.exp(np.minimum((V-VT)/DT,20.))
  h=ca**n/(ca**n+K**n)
  dV=(-GL*(V-EL)+ex-w1-gSK*h*(V-EK)+I)/C
  V=np.where(act,np.minimum(V+dt*dV,VPK),V);ref-=dt   # clamp at spike peak (no one-step overshoot)
  w1+=dt*(a1*(V-EL)-w1)/tw1;ca*=dca
  f=V>=VPK
  if f.any():
   for i in np.where(f)[0]:sp[i].append(t)
   V[f]=Vr;w1[f]+=b1;ca[f]+=1.;ref[f]=REF
 return [np.array(s) for s in sp]
