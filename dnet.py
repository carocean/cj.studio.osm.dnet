# dnet.py —— 网络档事件驱动写法（dnet.c）之 Python 接口（2026-12-11）。用法：dnet.run(n,S,T,noise,inp)，与 vis.run 同签名同语义；DNOISE=1 时噪声由 C 内生（速度档），否则由 Python 按原序产生（核对档）。
# 外入与噪声仍在 Python 中按原次序逐步产生（同一随机序列），C 只做步进。结构体字段由 cnet.c 之 typedef 自动生成，免错位。
import ctypes as C,numpy as np,re,os,math,adex
_D=os.path.dirname(os.path.abspath(__file__));lib=C.CDLL(os.path.join(_D,'libdnet.so'))
def _fields():
  src=open(os.path.join(_D,'dnet.c')).read();body=src[src.index('typedef struct{')+15:src.index('} Net;')]
  body=re.sub(r'/\*.*?\*/','',body,flags=re.S);F=[]
  tm={'int':C.c_int,'double':C.c_double,'I64':C.c_int64,'uint8_t':C.c_uint8,'uint64_t':C.c_uint64}
  for stmt in body.split(';'):
    stmt=stmt.strip()
    if not stmt:continue
    tp,rest=stmt.split(None,1)
    for v in rest.split(','):
      v=v.strip();k=v.count('*');nm=v.replace('*','');ar=None
      if '[' in nm:nm,ar=nm.split('[');ar=int(ar.rstrip(']'))
      t=tm[tp]
      for _ in range(k):t=C.POINTER(t)
      if ar:t=t*ar
      F.append((nm,t))
  return F
class CNet(C.Structure):_fields_=_fields()
lib.dn_new.restype=C.POINTER(CNet);lib.dn_run.restype=C.c_int;lib.dn_run.argtypes=[C.POINTER(CNet),C.c_int,C.POINTER(C.c_double)];lib.dn_seed.argtypes=[C.POINTER(CNet),C.c_uint64];lib.dn_catchall.argtypes=[C.POINTER(CNet)]
lib.dn_qbuf.restype=C.POINTER(C.c_int64);lib.dn_qkey.restype=C.c_int64;lib.dn_qpush.argtypes=[C.POINTER(CNet),C.c_int64,C.c_int64]
for f in ('dn_qsize','dn_qkey','dn_qbuf','dn_qclear'):getattr(lib,f).argtypes=[C.POINTER(CNet),C.c_int]
lib.dn_qinit.argtypes=[C.POINTER(CNet),C.c_int];lib.dn_work.argtypes=[C.POINTER(CNet)]
UNSUP=('lmod','rfb','xagate','reres','iapass','ssa','het')
def _ptr(a,ct):
  assert a.flags['C_CONTIGUOUS'],'非连续';return a.ctypes.data_as(C.POINTER(ct))
class Engine:
  def __init__(s,n,dt=0.05):
    for k in UNSUP:assert not getattr(n,k,False),'C 版不支持 '+k
    assert not n.plastic and not n.ip.any() and getattr(n,'wIF',None) is None
    assert n.irule in ('bound','flow')
    assert n.irule in ('bound','flow')
    if getattr(n,'pgate',False):assert getattr(n,'gmaxp',0),'C 版只支持毛塞 gmaxp 支'
    s.n=n;s.dt=dt;s.keep=[];p=s.p=lib.dn_new();c=p.contents;s.c=c
    import os as _o;c.noise_c=int(bool(_o.environ.get('DNOISE')))
    if c.noise_c:
      rs=getattr(n,'dn_rs',None)
      if rs is None:lib.dn_seed(p,int(getattr(n,'dn_seed',12345)))
      else:
        for i_ in range(4):c.rs[i_]=int(rs[i_])
    c.N,c.M,c.dt=n.N,n.M,dt
    s.depression_defaults={}
    s.bind()
    P=n.P;ca=P.ca
    for k,v in dict(gA=P.gA,gN=P.gN,gG=P.gG,Egaba=P.Egaba,tA=P.tA,tG=P.tG,U=P.U,K=float(P.K),kca=P.cao/P.cao_fit,nrm=n.nrm,trN=ca['trN'],tdN=ca['tdN'],tb=ca['tb'],Ae=ca['Ae'],Ab=ca['Ab'],aN=ca['aN'],tau_c=ca['tau_c'],tau_v=ca['tau_v'],teA=ca['teA'],aV=ca['aV'],tv=ca['tv'],
        GL=adex.GL,EL=adex.EL,VPK=adex.VPK,REF=adex.REF,EK=adex.EK,ENA=55.,C=n.C,VT=n.VT,DT=n.DT,Vr=n.Vr,a1=n.a1,tw1=n.tw1,b1=n.b1,gSK=n.gSK,tca=n.tca,Kh=n.Kh,nh=n.nh).items():setattr(c,k,float(v))
    # 出连接 CSR（按连接下标升序）
    o=np.argsort(n.pre,kind='stable');s.outidx=np.ascontiguousarray(o.astype(np.int64));cnt=np.bincount(n.pre,minlength=n.N);s.outptr=np.r_[0,np.cumsum(cnt)].astype(np.int64)
    c.outidx=_ptr(s.outidx,C.c_int64);c.outptr=_ptr(s.outptr,C.c_int64)
    R=int(math.ceil(float(n.dl.max())/dt))+8;lib.dn_qinit(p,R);lib.dn_work(p);s.R=R
  def bind(s):
    """把 Python 侧数组之指针、标量交给 C（每次 run 前调，Python 侧若换了数组对象亦得更新）"""
    n,c=s.n,s.c;keep=[]
    def A(nm,ct=C.c_double,attr=None,arr=None):
      a=getattr(n,attr or nm) if arr is None else arr
      if arr is None and not a.flags['C_CONTIGUOUS']:a=np.ascontiguousarray(a);setattr(n,attr or nm,a)   # 如 pre/post 为连接表之列视图：换成同值之连续副本（原式只读之）
      if ct is C.c_uint8:a=a.view(np.uint8) if a.dtype==bool else a
      keep.append(a);setattr(c,nm,_ptr(a,ct))
    if getattr(n,'GA',None) is None or len(n.GA)!=n.N:   # 逐连接电流核并为后元总量（线性，数学全同）
      n.GA=np.bincount(n.post,n.Ac*n.Wc,minlength=n.N);n.GNr=np.bincount(n.post,n.nr*n.Wc,minlength=n.N);n.GNd=np.bincount(n.post,n.nd*n.Wc,minlength=n.N);n.GG=np.bincount(n.post,n.Gc,minlength=n.N)
    if getattr(n,'lastk',None) is None or len(n.lastk)!=n.M:n.lastk=np.full(n.M,int(n.kstep)-1,dtype=np.int64)
    for k in ('V','w1','ca','ref','yE','intr','dVT','GA','GNr','GNd','GG'):A(k)
    for k in ('x','gconn','wX','wI','dl','Wc'):A(k)
    for k, value in (('Uc', n.P.U), ('trc', n.P.trec)):
      if getattr(n,k,None) is None:
        if k not in s.depression_defaults:s.depression_defaults[k]=np.full(n.M,value,dtype=float)
        A(k,arr=s.depression_defaults[k])
      else:A(k)
    A('lastk',C.c_int64)
    A('pre',C.c_int64);A('post',C.c_int64);A('inh',C.c_uint8);A('xflow',C.c_uint8)
    c.has_wF=int(getattr(n,'wF',None) is not None)
    if c.has_wF:A('wF');A('fmask',C.c_uint8);c.fbound=int(bool(getattr(n,'fbound',False)));c.etaFF,c.wFmax,c.kdF,c.tauFF=float(n.etaFF),float(n.wFmax),float(getattr(n,'kdF',1.)),float(n.tauFF)
    else:s.zero=np.zeros(n.M);A('wF',arr=s.zero)
    c.Vlo,c.thI=float(getattr(n,'Vlo',-58.)),float(getattr(n,'thI',0.3))
    c.chan=int(bool(getattr(n,'chan',False)))
    if not c.chan:s.zc=np.zeros(n.M);A('wC',arr=s.zc)
    if c.chan:A('wC');A('cmask',C.c_uint8);c.etaC,c.wCmax,c.tauC=float(n.etaC),float(n.wCmax),float(n.tauC)
    c.pgate=int(bool(getattr(n,'pgate',False)))
    c.pg2=int(bool(getattr(n,'pg2',0)))
    c.cov=int(bool(getattr(n,'cov',0)))
    if c.cov:
      A('covm',C.c_uint8);A('yEbar');c.tauB=float(n.tauB);c.Sx=float(getattr(n,'Sx',0.));c.Zo=float(getattr(n,'Zo',0.))
      if getattr(n,'yS',None) is None or len(n.yS)!=n.N:n.yS=np.zeros(n.N)
      A('yS');c.tauS=float(getattr(n,'tauS',200.))
    if c.pg2:A('pgm2',C.c_uint8);A('gtr2');c.pA2,c.gm2,c.K2=float(n.pA2),float(n.gm2),float(getattr(n,'K2',0.))
    c.shunt=int(bool(getattr(n,'shunt',0)))
    if c.shunt:A('shm',C.c_int64);A('colw');A('icnt');c.kS=float(n.kS)
    if c.pgate:A('pgm',C.c_uint8);A('ebm',C.c_uint8);A('ncolp',C.c_int64);A('gtr');c.L=len(n.gtr);c.g0,c.gmaxp,c.tauG=float(n.g0),float(n.gmaxp),float(n.tauG);c.pmode=int(getattr(n,'pmode',0));c.pA=float(getattr(n,'pA',0.));c.pK=float(getattr(n,'pK',1.));c.cgate=int(getattr(n,'cgate',0));c.cg0=float(getattr(n,'cg0',1.));c.cgrel=int(getattr(n,'cgrel',0))
    c.igate=int(bool(getattr(n,'igate',False)))
    if c.igate:A('igc',C.c_int64);A('igk',C.c_int64);A('iax',C.c_uint8);A('gI');A('pI');c.nG=len(n.gI);c.ig0,c.iKg,c.tauIG,c.tauIP2,c.iKp=(float(getattr(n,k)) for k in ('ig0','iKg','tauIG','tauIP2','iKp'))
    c.rgate=int(bool(getattr(n,'rgate',False)))
    if c.rgate:A('rgm',C.c_uint8);A('rgc',C.c_int64);A('rT');c.rKr,c.tauRT=float(n.rKr),float(n.tauRT)
    c.nGB=0 if getattr(n,'gbi',None) is None else len(n.gbi)
    if c.nGB:A('gbi',C.c_int64);A('gbpos',C.c_int64);A('gbm',C.c_uint8);A('Rb');A('Gb');A('gbg')
    c.has_modsrc=int(getattr(n,'modsrc',None) is not None);c.tauM=float(getattr(n,'tauM',100.))
    if c.has_modsrc:mk=np.zeros(n.N,np.uint8);mk[np.asarray(n.modsrc)]=1;A('srcmark',C.c_uint8,arr=mk);c.srclen=float(len(n.modsrc));c.mod=float(n.mod)
    c.has_xmod=int(getattr(n,'xmod',None) is not None)
    if c.has_xmod:A('xmod',C.c_uint8)
    c.has_msheet=int(getattr(n,'msheet',None) is not None)
    if c.has_msheet:
      ns=len(n.modsrcs);assert ns<=8;mk=np.zeros((ns,n.N),np.uint8)
      for k,src in enumerate(n.modsrcs):mk[k,np.asarray(src)]=1
      mk=np.ascontiguousarray(mk.ravel());A('sheetmark',C.c_uint8,arr=mk);s.sl=np.array([float(len(x)) for x in n.modsrcs]);A('sheetlen',arr=s.sl);A('msheet',C.c_int64);A('modv');c.nsheet=ns
    c.gate=int(bool(n.gate));c.etaX,c.thX,c.wXmax,c.tauX=float(n.etaX),float(getattr(n,'thX',0.)),float(n.wXmax),float(n.tauX)
    c.has_im=int(getattr(n,'etaIm',None) is not None)
    if c.has_im:A('etaIm');A('tauIv')
    c.has_em=int(getattr(n,'etaXm',None) is not None)
    if c.has_em:A('etaXm');A('tauXv')
    c.istdp=int(bool(n.istdp));c.irule={'bound':1,'flow':2}.get(n.irule,0);c.etaF,c.wImax,c.kdI,c.tauF=float(n.etaF),float(n.wImax),float(getattr(n,'kdI',1.)),float(n.tauF)
    xn=getattr(n,'xnorm',None) or []
    c.nxn=len(xn)
    if xn:
      idx=np.ascontiguousarray(np.concatenate([np.asarray(m_,np.int64) if np.asarray(m_).dtype!=bool else np.nonzero(m_)[0].astype(np.int64) for m_,_ in xn]))
      ptr=np.r_[0,np.cumsum([len(np.asarray(m_)) if np.asarray(m_).dtype!=bool else int(np.asarray(m_).sum()) for m_,_ in xn])].astype(np.int64)
      tot=np.ascontiguousarray(np.concatenate([np.asarray(t_,float) for _,t_ in xn]));tp=np.r_[0,np.cumsum([len(t_) for _,t_ in xn])].astype(np.int64)
      A('xnidx',C.c_int64,arr=idx);A('xnptr',C.c_int64,arr=ptr);A('xntot',arr=tot);A('xntotptr',C.c_int64,arr=tp)
    c.Lmod=int(getattr(n,'Lmod',0));c.vmath=int(bool(getattr(n,'vmath',1) and __import__('os').environ.get('DVMATH','1')!='0'))
    c.misk=float(getattr(n,'misk',0.));c.misth=float(getattr(n,'misth',150.))
    if c.misk>0. and getattr(n,'mcode',None) is not None:
      A('mcode',C.c_int64);Lg=len(n.gtr)
      if getattr(n,'mwin',None) is None or len(n.mwin)!=6*Lg+2:n.mwin=np.zeros(6*Lg+2)
      A('mwin')
    c.t=float(n.t);c.kstep=int(n.kstep);c.kabs=int(n.kstep)
    s.keep=keep
  def q_in(s):
    p=s.p;k0=int(round(s.n.t/s.dt))
    for key in sorted(s.n.queue):
      kk=min(max(key,k0),k0+s.R-1)   # 2026-12-13 修：t 累加浮点漂移至 .5 边界时 round 与 rint 差一步，越环之键夹回环内（只差一步，非改机制）
      for cc in s.n.queue[key]:lib.dn_qpush(p,kk,cc)
    s.n.queue={}
  def q_out(s):
    q={}
    for r in range(s.R):
      m=lib.dn_qsize(s.p,r)
      if m:q[int(lib.dn_qkey(s.p,r))]=np.ctypeslib.as_array(lib.dn_qbuf(s.p,r),(m,)).tolist();lib.dn_qclear(s.p,r)
    s.n.queue=q
  def sync_out(s):
    c=s.c;n=s.n;lib.dn_catchall(s.p);n.t=c.t;n.kstep=int(c.kstep)
    if c.noise_c:n.dn_rs=[int(c.rs[i]) for i in range(4)]
    n.dn_used=True
    if c.has_modsrc:n.mod=c.mod
_ENG={}
def engine(n):
  e=_ENG.get(id(n))
  if e is None or e.n is not n or e.c.N!=n.N or e.c.M!=n.M:e=Engine(n);_ENG[id(n)]=e   # 网络接长后重建
  return e
def run(n,S,T,noise,inp=None,sigma=1.5,mu=0.3,chunk=200):
  """与 vis.run 同：逐步之外入 I＝mu+sigma·噪声（同一随机序列、同一抽取次序）＋inp(t)"""
  e=engine(n);e.bind();e.c.mu,e.c.sigma=float(mu),float(sigma);e.q_in();dt=e.dt;t1=n.t+T;tt=n.t;N=S['N']
  Nb=S.get('Nb') if (S.get('Nb') and S['Nb']<S['N']) else None
  buf=np.empty((chunk,N))
  try:
    while tt<t1-1e-9:
      # 先定本块步数（同原式之步进判据），再一次抽出本块噪声（与逐步抽取同一序列）
      ts=[];x=tt
      while len(ts)<chunk and x<t1-1e-9:ts.append(x);x+=dt
      k=len(ts)
      if e.c.noise_c:buf[:k]=0.
      else:buf[:k]=mu+sigma*noise.standard_normal((k,N))
      if inp is not None:
        for j,x in enumerate(ts):
          v=inp(x) if callable(inp) else inp
          if v is not None:buf[j]+=v
      ns=lib.dn_run(e.p,k,buf.ctypes.data_as(C.POINTER(C.c_double)))
      if ns:
        ts_=np.ctypeslib.as_array(e.c.spt,(ns,));ii=np.ctypeslib.as_array(e.c.spi,(ns,))
        n.spikes.extend(zip(ts_.tolist(),ii.tolist()))
      tt=e.c.t
  finally:
    e.sync_out();e.q_out()
  return n
