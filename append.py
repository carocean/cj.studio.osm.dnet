# 原位接长（2026-12-09）：向已长成之网接新细胞、新连接（含与旧细胞之间者），一律接在末尾；旧前缀原样不动。
import numpy as np
def append(n,S,pops,conns,seed=0):
  """pops: [(名, 个数, 'glutamate'|'GABA')]；conns: [(前名或下标, 后名或下标, 概率或函数(p,q)->概率阵, 标签, 增益, dict(xflow=,dl=,U=,trec=))]。
  返回 n, S（S 新增各名之下标、col 记 -1、tag 接长）。"""
  rng=np.random.default_rng(seed);N0,M0,K=n.N,n.M,n.P.K
  cinh=np.zeros(N0,bool);cinh[n.pre[n.inh]]=True
  idx={};N=N0;inh_new=[]
  for nm,k,tr in pops:idx[nm]=np.arange(N,N+k);N+=k;inh_new+= [tr=='GABA']*k
  cinh=np.r_[cinh,np.array(inh_new,bool)]
  get=lambda x:idx[x] if isinstance(x,str) and x in idx else (S[x] if isinstance(x,str) else np.asarray(x))
  P=[];Q=[];T=[];Gn=[];XF=[];DL=[];UU=[];TR=[]
  for pre,post,prob,tg,g,o in conns:
    a=get(pre);b=get(post);pr=prob(a[:,None],b[None,:]) if callable(prob) else np.full((len(a),len(b)),prob)
    m=rng.random(pr.shape)<pr;i,j=np.nonzero(m);ok=a[i]!=b[j];i,j=i[ok],j[ok]
    P.append(a[i]);Q.append(b[j]);T+=[tg]*len(i);Gn.append(np.full(len(i),float(g)));XF.append(np.full(len(i),bool(o.get('xflow',False))))
    dl=o.get('dl');DL.append(rng.uniform(dl[0],dl[1],len(i)) if dl else np.full(len(i),n.P.delay))
    UU.append(np.full(len(i),o.get('U',n.P.U)));TR.append(np.full(len(i),o.get('trec',n.P.trec)))
  P=np.concatenate(P);Q=np.concatenate(Q);M1=len(P);dN=N-N0
  from adex import EL
  cell=dict(V=n.Vrest,w1=n.a1*(n.Vrest-EL))
  conn=dict(x=1.,wX=1.,wI=1.,gconn=None,dl=None,Uc=None,trc=None,xflow=None,inh=None,pre=None,post=None)
  for k,v in list(vars(n).items()):
    if not isinstance(v,np.ndarray) or v.ndim==0:continue
    L0=v.shape[0]
    if L0==N0 and k not in ('gbpos',):
      fill=cell.get(k,-1 if k=='smi' else 0);setattr(n,k,np.concatenate([v,np.full((dN,)+v.shape[1:],fill,dtype=v.dtype)]))
    elif L0==M0:
      if k=='pre':new=P
      elif k=='post':new=Q
      elif k=='gconn':new=np.concatenate(Gn)
      elif k=='dl':new=np.concatenate(DL)
      elif k=='Uc':new=np.concatenate(UU)
      elif k=='trc':new=np.concatenate(TR)
      elif k=='xflow':new=np.concatenate(XF)
      elif k=='inh':new=cinh[P]
      elif k=='gbpos':new=np.full(M1,-1)
      else:new=np.full((M1,)+v.shape[1:],conn.get(k,0) if conn.get(k) is not None else (-1 if k=='smi' else 0),dtype=v.dtype)
      setattr(n,k,np.concatenate([v,new]))
    elif L0==M0*K:
      if k=='cpost':new=np.repeat(Q,K)
      elif k=='cconn':new=np.repeat(np.arange(M0,M0+M1),K)
      elif k=='rho':new=np.full(M1*K,0.5) if not n.plastic else (rng.random(M1*K)<0.5).astype(float)
      else:new=np.zeros((M1*K,)+v.shape[1:],dtype=v.dtype)
      setattr(n,k,np.concatenate([v,new]))
  if getattr(n,'Uc',None) is None:n.Uc=np.r_[np.full(M0,n.P.U),np.concatenate(UU)];n.trc=np.r_[np.full(M0,n.P.trec),np.concatenate(TR)]
  n.N=N;n.M=M0+M1;n._refreshW()
  S=dict(S);S.update(idx);S['N']=N;S['col']=np.r_[S['col'],np.full(dN,-1)];S['pos']=np.r_[S['pos'],np.full(dN,-1.)];S['tag']=np.r_[S['tag'],np.array(T)]
  if 'sheet' in S:S['sheet']=np.r_[S['sheet'],np.full(dN,2)]
  return n,S
