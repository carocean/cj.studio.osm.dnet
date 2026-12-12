"""mc-v3.1: + optional heterosynaptic conservation (s.het; off by default => identical to mc-v3).
mc-v3: net_red2 + per-connection conduction delay s.dl (ms; default = P.delay everywhere = identical to net_red2).
v0.41: fast form of net_red.py (same model; see _refreshW / step comments)."""
"""v0.31 network tier ('平凡神经元 网络档'). Vectorised point neurons (adex.py: AdEx + SK-like) with
per-contact synapses: AMPA + NMDA (Mg block at soma V), Tsodyks-Markram depression per connection,
two-pool spine Ca (ca_red.py calibration) and an online Graupner-Brunel rho per contact (Euler-Maruyama).
Compatibility slots kept: transmitter per source ('glutamate'|'GABA'), intrinsic drive per neuron (pacemaker).
Units: mV, ms, nA, uS, uM."""
import json,numpy as np
from math import exp,log
class Params:
 def __init__(s,adex=None,ca=None,gb=None):
  s.adex=adex or json.load(open('adex_fit.json'))['params']
  s.ca=ca or json.load(open('ca_fit2.json'))['params']
  g=gb or json.load(open('gb_fit_net.json'))['params']   # network tier's own GB fit (gb_fit_net.py)
  s.thd,s.thp,s.gd,s.gp,s.sig,s.tau,s.b=(g[k] for k in ('theta_d_uM','theta_p_uM','gamma_d','gamma_p','sigma','tau_s','b'))
  s.tau*=1000.                       # s -> ms
  s.cao=2.5;s.cao_fit=2.5           # v0.34: extracellular Ca (mM). Rule fitted at Sjostrom 2001 ACSF (2.5 mM); in vivo ~1.3 mM
  s.U,s.trec=0.16,75.               # TM depression matched to v1.0 (20 Hz: 0.92/0.90/0.89; trec = v1.0 RECOVERY_MS). Measured L5 (Tsodyks & Markram 1997: U .55-.67, trec 450-800 ms) is a declared C3 deviation of both tiers
  s.delay=0.6                        # pre soma spike -> EPSP onset (v1.0: 0.57 ms); refined by calibrate_epsp
  e=json.load(open('epsp_cal.json'));s.tA,s.gA,s.gN,s.delay=e['tA_ms'],e['gA_uS_per_contact'],e['gN_uS_per_contact'],e['delay_ms']   # cal_epsp.py vs v1.0
  s.K=5;i=json.load(open('ipsp_cal.json'));s.Egaba,s.tG,s.gG=i['Egaba'],i['tG_ms'],i['gG_uS_per_contact']   # cal_ipsp.py vs v1.0 perisomatic GABA (v0.32)
class Net:
 def __init__(s,N,conn,P=None,seed=0,transmitter=None,plastic=True,intrinsic=None):
  """conn: array (M,2) of (pre,post) connections; each connection has P.K contacts."""
  s.P=P or Params();p=s.P;a=p.adex;c=p.ca;s.N=N;s.rng=np.random.default_rng(seed)
  s.C,s.VT,s.DT,s.Vr,s.a1,s.tw1,s.b1,s.gSK,s.tca,s.Kh,s.nh=(a[k] for k in ('C','VT','DT','Vr','a1','tw1','b1','gSK','tca','K','n'))
  s.pre=np.asarray(conn[:,0]);s.post=np.asarray(conn[:,1]);M=len(s.pre);s.M=M;K=p.K
  s.cpost=np.repeat(s.post,K);s.cconn=np.repeat(np.arange(M),K)          # contact -> post neuron / connection
  s.inh=np.zeros(M,bool) if transmitter is None else (np.asarray(transmitter)[s.pre]=='GABA')
  from scipy.optimize import brentq
  # v0.32: start at the true resting fixed point (the AdEx exponential term shifts rest slightly above EL)
  vr=brentq(lambda v:-GL*(v-EL)+GL*s.DT*np.exp((v-s.VT)/s.DT)-s.a1*(v-EL),EL-5,s.VT-1e-3*0-1.)
  s.Vrest=vr;s.V=np.full(N,vr);s.u=np.zeros(N);s.w1=np.full(N,s.a1*(vr-EL));s.ca=np.zeros(N);s.ref=np.zeros(N);s.bA=np.zeros(N)
  s.x=np.ones(M)                                                          # TM resources per connection
  n=M*K
  # v0.41 speed-up (same model): kernels per connection (the K contacts of a connection share the presynaptic events),
  # weighted by the contacts' summed efficacy Wc (refreshed every NSUB steps; rho changes on a ~346 s scale).
  # Spine NMDA-Ca is linear in the contact efficacy: cN_contact = w_contact * Cc_conn exactly; VGCC Ca is identical for all
  # contacts on a neuron: cV per neuron. The GB rule is integrated per contact every NSUB steps (Euler-Maruyama, dt*NSUB).
  s.Ac=np.zeros(M);s.nr=np.zeros(M);s.nd=np.zeros(M);s.e1=np.zeros(M);s.e2=np.zeros(M);s.Cc=np.zeros(M);s.cVn=np.zeros(N);s.Gc=np.zeros(M)
  s.NSUB=5;s.kstep=0;s.Hp_acc=np.zeros(n);s.Hd_acc=np.zeros(n);s.nacc=0
  s.rho=(s.rng.random(n)<0.5).astype(float) if plastic else np.full(n,0.5)  # beta = 0.5 initially DOWN
  s.plastic=plastic;s.intr=np.zeros(N) if intrinsic is None else np.asarray(intrinsic,float)
  tr,td=c['trN'],c['tdN'];tp=td*tr/(td-tr)*log(td/tr);s.nrm=1/(exp(-tp/td)-exp(-tp/tr))
  # v0.35 inhibitory plasticity on I->E (and I->I) connections (Vogels et al. 2011): on pre: w += eta*(y_post - alpha);
  # on post: w += eta*y_pre; traces tau 20 ms; alpha = 2*r0*tau, r0 = 3 Hz. wI multiplies the GABA conductance.
  s.gconn=np.ones(M)        # v0.35 static per-connection gain (anatomical strength, e.g. strong pacemaker->interneuron projections)
  s.wI=np.ones(M);s.yI=np.zeros(M);s.yE=np.zeros(N);s.istdp=plastic;s.etaI=0.02;s.alphaI=2*3e-3*20.;s.wImax=10.
  # v0.35 irule: 'vogels' (homeostatic iSTDP) or 'flow' (author rule 7: each spike passing deepens the inhibitory
  # pathway, saturating at wImax; unused pathways fade back to 1 with tau_forget: 'pass -> deeper, unused -> fainter')
  s.irule='vogels';s.etaF=0.02;s.tauF=60000.
  # v0.35 intrinsic excitability plasticity (LTP-IE; Campanac et al. 2013, PV basket cells): each spike of an enabled
  # neuron lowers its threshold toward dVTmin (saturating); unused, it recovers with tauIP ('deeper -> lower threshold').
  s.dVT=np.zeros(N);s.ip=np.zeros(N,bool);s.etaIP=0.05;s.dVTmin=-6.;s.tauIP=300000.
  # v0.37 Hebbian flow on excitatory inputs to interneurons (E->PV LTP needs postsynaptic activity: Kullmann & Lamsa 2007);
  # same generic form as the 势引组式 substrate: on pre spike dw = eta*y_post*(wmax-w)/wmax; unused, it fades back to 1 (tau)
  s.gate=True   # v0.39: shaping plasticity (inhibitory-pathway deepening, inputs onto interneurons) only while intent tunes (学必调形，用不调形)
  s.wX=np.ones(M);s.xflow=np.zeros(M,bool);s.etaX=0.05;s.wXmax=5.;s.tauX=60000.
  s.dl=np.full(M,s.P.delay)
  s.het=False;s.hetN=400;s.hetthr=0.02;s.hetmax=0.5
  s.gbi=None
  s.queue={};s.t=0.;s.spikes=[];s._refreshW()
 def enable_gabab(s,mask,g):
  """慢抑制 GABA_B（K⁺ 电导、G 蛋白协同，n=4）。mask：哪些（抑制性）连接带 GABA_B；g：每连接最大电导（µS）。"""
  s.gbm=np.asarray(mask,bool)&s.inh;s.gbi=np.where(s.gbm)[0];s.gbpos=np.full(s.M,-1);s.gbpos[s.gbi]=np.arange(len(s.gbi))
  s.Rb=np.zeros(len(s.gbi));s.Gb=np.zeros(len(s.gbi));s.gbg=np.full(len(s.gbi),float(g))
 def weight(s):
  """contact efficacy: DOWN=1, UP=b (continuous in rho), normalised so the beta=0.5 mean is 1."""
  return (1+(s.P.b-1)*s.rho)/(0.5+0.5*s.P.b)
 def _refreshW(s):
  s.wc=s.weight();s.Wc=s.wc.reshape(s.M,s.P.K).sum(1)
 def _M(s,pq):
  """第三因子：同场多回路时按后元所属回路取各自之调制（msheet）；否则全场一个"""
  return s.modv[s.msheet[pq]] if getattr(s,'msheet',None) is not None else s.mod
 def force(s,idx):
  """force somatic spikes now (protocol stimulation)"""
  s.V[np.asarray(idx)]=VPK+1.
 def step(s,dt,I=0.):
  p=s.P;c=p.ca;K=p.K;t=s.t
  ev=s.queue.pop(round(t/dt),None)
  if ev is not None:
   m=np.asarray(ev)
   Uc=s.Uc[m] if getattr(s,'Uc',None) is not None else p.U;rel=Uc*s.x[m];s.x[m]-=rel;scale=rel/Uc*s.gconn[m]*(s.wX[m]+s.wF[m] if getattr(s,'wF',None) is not None else s.wX[m])   # vis：可逐连接设 U；wF＝快分量（一次调谐之内逐轮渐清）
   if getattr(s,'ssa',False):                         # SOM 式刺激特异适应：e→sm 突触随同列反复到达而易化（数秒恢复），sm 抑经验片入口——只压反复者，新者仍过（Natan 等 2015）
    ms=s.smm[m]
    if ms.any():
     ii=s.smi[m[ms]];scale[ms]=scale[ms]*(1.+s.fS[ii]);s.fS[ii]+=s.etaS*(s.fSmax-s.fS[ii])
   if getattr(s,'chan',False):                         # 2026-12-07 等之浅痕：e→b 之快层加深，流过即增其通，数秒退回
    mc_=s.cmask[m]
    if mc_.any():ic=m[mc_];scale[mc_]=scale[mc_]*(1.+s.wC[ic])
   if getattr(s,'pgate',False):                       # 毛塞：本列方位靶 pb 的到达迹开合本列 e→b（感知经验回路，2026-11-29）
    mg=s.pgm[m]
    if mg.any():np.add.at(s.gtr,s.ncolp[s.post[m[mg]]],1.)
    me_=s.ebm[m]
    if me_.any():
     if getattr(s,'gmaxp',0):                         # 毛塞的归一（峰归一：本列方位迹与全场峰之比的高次幂——只开峰处，Reynolds & Heeger 2009 的指数归一）
      gr=s.gtr[s.ncolp[s.post[m[me_]]]]/(s.gtr.max()+1e-6);ge=s.g0+(1.-s.g0)*gr**s.gmaxp
     elif getattr(s,'grel',0):                          # 毛塞的归一：开合看本列方位迹相对全场均值（注意归一化，Reynolds & Heeger 2009）
      gr=s.gtr[s.ncolp[s.post[m[me_]]]]/(s.gtr.mean()+1e-6);ge=s.g0+(1.-s.g0)*np.clip((gr-1.)/(s.grel-1.),0.,1.)**getattr(s,'gpow',1.)
     else:ge=s.g0+(1.-s.g0)*np.minimum(1.,s.gtr[s.ncolp[s.post[m[me_]]]]/s.Kg)**getattr(s,'gpow',1.)
     scale[me_]=scale[me_]*ge
   if getattr(s,'igate',False):                       # 2026-12-09 欲门（第三步）：门控调谐线之到达按本维门迹开合；实际通过量记为过门之迹
    mg_=s.igc[m]>=0
    if mg_.any():
     kk_=s.igc[m[mg_]];ge_=s.ig0+(1.-s.ig0)*np.minimum(1.,s.gI[kk_]/s.iKg)**2;scale[mg_]=scale[mg_]*ge_;np.add.at(s.pI,kk_,ge_)
   if getattr(s,'rgate',False):                       # 2026-12-10 环之力：环→维之到达积为该维之力迹（不注电流，流经加深成律）；偏流线之通过按力迹之 S 形开合——向来自偏流、力来自环，相会方通
    mr_=s.rgm[m]
    if mr_.any():np.add.at(s.rT,s.igk[s.post[m[mr_]]],s.wX[m[mr_]])
    mq_=s.rgc[m]>=0
    if mq_.any():q_=s.rT[s.rgc[m[mq_]]]/s.rKr;scale[mq_]=scale[mq_]*(q_*q_/(1.+q_*q_))
   if getattr(s,'xagate',False) and getattr(s,'pgate',False):   # 2026-12-02 剩差→源动亦经毛塞：只瞩处之差导调谐（内九：抑制非目标方位；至靶或止或导）
    mq=s.xam[m]
    if mq.any():gq=s.gtr[s.ncolp[s.pre[m[mq]]]]/(s.gtr.max()+1e-6);scale[mq]=scale[mq]*(s.g0+(1.-s.g0)*gq**s.gmaxp)
   if getattr(s,'reres',False):                      # 2026-12-01 只让未对上之显著重入：PB→IA 之到达按本列剩差迹开合（剩差尽则重入断，意向维于瞩处渐歇）
    mr=s.rem[m]
    if mr.any():cr=s.ncolp[s.post[m[mr]]];scale[mr]=scale[mr]*(s.rtr[cr]/(s.rtr[cr]+s.Krr))
   if getattr(s,'lmod',False):                         # vis·知焦：源动经 a→b 的实际传递受 q 的突触前抑制（抑制渗入 b）；局部第三因子＝该列实际收到的源动
    ma=s.abm[m]
    if ma.any():
     cc=s.mcol[s.post[m[ma]]];g=1./(1.+s.Pq[cc]);scale[ma]=scale[ma]*g;np.add.at(s.modpos,cc,g/s.Nab[cc])
   if getattr(s,'rfb',False):                         # 2026-11-28 作者 21:02 选 1：剩差元（返回偏流）的脉冲在其所在列留下局部调制迹，快层加深须此迹在（有剩差处改形，已对齐处不再推深）
    mr=s.rxa[m]
    if mr.any():np.add.at(s.rres,s.ncol[s.pre[m[mr]]],1.)
   if getattr(s,'chan',False):
    ic=m[s.cmask[m]]
    if len(ic):s.wC[ic]+=s.etaC*np.maximum(s.yE[s.post[ic]]-getattr(s,'thX',0.),0.)*(s.wCmax-s.wC[ic])/s.wCmax
   mx=m[s.xflow[m]]
   if len(mx) and s.gate and getattr(s,'iapass',False):mx_=mx[s.iam[mx]];mx=mx[~s.iam[mx]];cp_=s.ncolp[s.post[mx_]];pf=s.ptr[cp_]/(s.ptr[cp_]+s.Kp);s.wX[mx_]+=s.etaX*np.maximum(s.yE[s.post[mx_]]-getattr(s,'thX',0.),0.)*(s.wXmax-s.wX[mx_])/s.wXmax*pf   # 2026-12-01 意向维之律：源动→意向维之加深，第三因子为本列过门而门后调谐成立之迹（XR 发放），走过门者成律，余者随 tauX 退浅
   if len(mx) and s.gate and getattr(s,'igate',False):   # 意向维之律：环→维之加深，第三因子为本维过门而门后调谐成立之迹（门控调谐线实际通过量）
    ma_=mx[s.iax[mx]];mx=mx[~s.iax[mx]]
    if len(ma_):k_=s.igk[s.post[ma_]];k_=np.where(k_>=0,k_,s.igc[ma_]);   # 修线后元非维元：取其所属之门
    if len(ma_):pf_=s.pI[k_]/(s.pI[k_]+s.iKp);s.wX[ma_]+=s.etaX*np.maximum(s.yE[s.post[ma_]]-getattr(s,'thX',0.),0.)*(s.wXmax-s.wX[ma_])/s.wXmax*pf_
   if len(mx) and s.gate:s.wX[mx]+=(s.etaX*s.etaXm[mx] if getattr(s,'etaXm',None) is not None else s.etaX)*np.maximum(s.yE[s.post[mx]]-getattr(s,'thX',0.),0.)*(s.wXmax-s.wX[mx])/s.wXmax*((np.where(s.xmod[mx],(s.modpos[s.mcol[s.post[mx]]] if getattr(s,'lmod',False) else s._M(s.post[mx])),1.) if getattr(s,'xmod',None) is not None else s._M(s.post[mx])) if getattr(s,'modsrc',None) is not None else 1.)   # mdl：第三因子 mod（源动调制）；vis：xmod 指定哪些流经受源动调制（形），其余（沟）不受
   if getattr(s,'wF',None) is not None and s.gate:      # 快分量：与慢沉积同一流经律、同受源动调制，学得快、数秒内回落（短时增强）
    mf=m[s.fmask[m]]
    if len(mf) and getattr(s,'fbound',False):          # 2026-11-28 作者 17:23 同意：快层改用边界律——后元去极而未发（未通过）→推深；后元已发（已通过）→退浅；静息→不变
     pq=s.post[mf];y=s.yE[pq];dep=(s.V[pq]>s.Vlo)&(y<s.thI);sp_=y>=s.thI;fm=((s.modpos[s.mcol[pq]] if getattr(s,'lmod',False) else s._M(pq)) if getattr(s,'modsrc',None) is not None else 1.)
     rg=(s.rres[s.ncol[pq]]/(s.rres[s.ncol[pq]]+s.Kr)) if getattr(s,'rfb',False) else 1.
     s.wF[mf]=np.clip(s.wF[mf]+s.etaFF*fm*(rg*dep*(s.wFmax-s.wF[mf])/s.wFmax-s.kdF*sp_*s.wF[mf]/s.wFmax),0.,s.wFmax)
    elif len(mf):s.wF[mf]=np.clip(s.wF[mf]+s.etaFF*np.maximum(s.yE[s.post[mf]]-getattr(s,'thX',0.),0.)*(s.wFmax-s.wF[mf])/s.wFmax*((s.modpos[s.mcol[s.post[mf]]] if getattr(s,'lmod',False) else s._M(s.post[mf])) if getattr(s,'modsrc',None) is not None else 1.),0.,s.wFmax)   # 2026-11-28 修：显式更新在源动成簇时步长过大会越过上限而发散，须截断
   ex=~s.inh[m];me=m[ex];se=scale[ex]
   np.add.at(s.Ac,me,se);np.add.at(s.nr,me,se);np.add.at(s.nd,me,se);np.add.at(s.e1,me,se)
   mi=m[~ex]
   if len(mi):
    s.yI[mi]+=1.
    if s.istdp and s.irule=='vogels':s.wI[mi]=np.clip(s.wI[mi]+s.etaI*(s.yE[s.post[mi]]-s.alphaI),0.,s.wImax)
    elif s.istdp and s.gate and s.irule=='bound':      # vis：边界积深（作者第十五条原话四：反复收束到信号活动边界，使抑制回路积深；中间通透）
     pq=s.post[mi];y=s.yE[pq];dep=(s.V[pq]>s.Vlo)&(y<s.thI);sp_=y>=s.thI;s.wI[mi]=np.clip(s.wI[mi]+(s.etaF*s.etaIm[mi] if getattr(s,'etaIm',None) is not None else s.etaF)*((s.modpos[s.mcol[pq]] if getattr(s,'lmod',False) else s._M(pq)) if getattr(s,'modsrc',None) is not None else 1.)*(dep*(s.wImax-s.wI[mi])/s.wImax-s.kdI*sp_*s.wI[mi]/s.wImax),0.2,s.wImax)   # 后元去极而未发（边界）→加深；后元近 20 ms 内已发（中间，抑制未挡住）→退浅；静息→不变
     if getattr(s,'wIF',None) is not None:            # 快分量：同一边界律（边界加深、中心退浅），学得快、数秒回落
      fm=((s.modpos[s.mcol[pq]] if getattr(s,'lmod',False) else s._M(pq)) if getattr(s,'modsrc',None) is not None else 1.)
      s.wIF[mi]=np.clip(s.wIF[mi]+s.etaFI*fm*(dep*(s.wIFmax-s.wIF[mi])/s.wIFmax-s.kdI*sp_*(s.wIF[mi]+s.wI[mi])/s.wImax),-s.wI[mi]+0.2,s.wIFmax)
    elif s.istdp and s.gate:s.wI[mi]+=s.etaF*(s.wImax-s.wI[mi])/s.wImax*(s._M(s.post[mi]) if getattr(s,'modsrc',None) is not None else 1.)   # vis：抑制流经加深亦受源动第三因子调制
    np.add.at(s.Gc,mi,p.gG*K*scale[~ex]*(s.wI[mi]+s.wIF[mi] if getattr(s,'wIF',None) is not None else s.wI[mi]))   # vis：wIF＝d→e 边界律的快分量
    if getattr(s,'gbi',None) is not None:                 # GABA_B（Destexhe et al. 1996 gabab.mod 动力学：K1 0.52, K2 0.0045, K3 0.18, K4 0.034, Kd 100, n 4, 0.5 mM×0.3 ms, E -95）：递质脉冲 0.5 mM×0.3 ms 驱受体 R
     mb=mi[s.gbm[mi]]
     if len(mb):j=s.gbpos[mb];s.Rb[j]+=0.52*0.5*0.3*(rel[~ex][s.gbm[mi]]/p.U)*(1.-s.Rb[j])
  s.x+=dt*(1-s.x)/(s.trc if getattr(s,'trc',None) is not None else p.trec)   # vis：可逐连接设恢复时间
  if s.istdp and s.irule in ('flow','bound'):s.wI+=dt*(1.-s.wI)/(s.tauIv if getattr(s,'tauIv',None) is not None else s.tauF)   # 2026-12-11 逐连接（维内远抑）
  if s.ip.any():s.dVT*=exp(-dt/s.tauIP)
  if s.xflow.any():s.wX[s.xflow]+=dt*(1.-s.wX[s.xflow])/(s.tauXv[s.xflow] if getattr(s,'tauXv',None) is not None else s.tauX)   # 2026-12-11 逐连接退浅时常
  if getattr(s,'wF',None) is not None:s.wF*=exp(-dt/s.tauFF)
  if getattr(s,'rfb',False):s.rres*=exp(-dt/s.tauR)
  if getattr(s,'pgate',False):s.gtr*=exp(-dt/s.tauG)
  if getattr(s,'chan',False):s.wC*=exp(-dt/s.tauC)
  if getattr(s,'rgate',False):s.rT*=exp(-dt/s.tauRT)
  if getattr(s,'igate',False):s.gI*=exp(-dt/s.tauIG);s.pI*=exp(-dt/s.tauIP2)
  if getattr(s,'iapass',False):s.ptr*=exp(-dt/s.tauP)
  if getattr(s,'reres',False):s.rtr*=exp(-dt/s.tauRR)
  if getattr(s,'ssa',False):s.fS*=exp(-dt/s.tauS)
  if getattr(s,'wIF',None) is not None:s.wIF*=exp(-dt/s.tauFI)
  s.yI*=exp(-dt/20.);s.yE*=exp(-dt/20.)
  if getattr(s,'gbi',None) is not None:s.Rb*=exp(-dt*0.0045);s.Gb+=dt*(0.18*s.Rb-0.034*s.Gb)   # K2,K3,K4（同上）
  if getattr(s,'modsrc',None) is not None:s.mod*=exp(-dt/s.tauM)
  if getattr(s,'msheet',None) is not None:s.modv*=exp(-dt/s.tauM)
  if getattr(s,'lmod',False):s.modpos*=exp(-dt/s.tauM);s.Pq*=exp(-dt/s.tauPq)
  V=s.V;post=s.post
  gNc=(s.nd-s.nr)*s.nrm                                 # per-connection NMDA gating (unweighted)
  Bn=1/(1+np.exp(-.062*V)/3.57)
  Vp=V[post]
  Isyn=np.bincount(post,(p.gA*s.Ac*s.Wc)*Vp+(p.gN*gNc*s.Wc)*Bn[post]*Vp+s.Gc*(Vp-p.Egaba),minlength=s.N)
  h=s.ca**s.nh/(s.ca**s.nh+s.Kh**s.nh);act=s.ref<=0
  if getattr(s,'gbi',None) is not None:g4=s.Gb**4;Isyn=Isyn+np.bincount(s.post[s.gbi],s.gbg*g4/(g4+100.),minlength=s.N)*(V-(-95.))   # n=4, Kd=100, E_K=-95 mV
  ex_=GL*s.DT*np.exp(np.minimum((V-s.VT-s.dVT)/s.DT,20.))
  Ipace=s.intr*(V-ENA)
  dV=(-GL*(V-EL)+ex_-s.w1-s.gSK*h*(V-EK)-Isyn+I-Ipace)/s.C
  s.V=np.where(act,np.minimum(V+dt*dV,VPK),V);s.ref-=dt
  s.w1+=dt*(s.a1*(s.V-EL)-s.w1)/s.tw1;s.ca*=exp(-dt/s.tca);s.bA*=exp(-dt/c['tb'])
  s.u+=dt*(-GL*s.u-Isyn+I-s.intr*(EL+s.u-ENA))/s.C
  Vs=EL+s.u[post]+c['Ae']*s.e2+c['Ab']*s.bA[post];Bs=1/(1+np.exp(-.062*Vs)/3.57)
  kca=p.cao/p.cao_fit
  s.Cc+=dt*(kca*c['aN']*gNc*Bs*(130.-Vs)-s.Cc/c['tau_c']);s.cVn*=exp(-dt/c['tau_v'])
  s.Ac*=exp(-dt/p.tA);s.Gc*=exp(-dt/p.tG);s.nr*=exp(-dt/c['trN']);s.nd*=exp(-dt/c['tdN'])
  s.e2=s.e2*exp(-dt/c['teA'])+s.e1*(dt/c['teA'])*exp(1.);s.e1*=exp(-dt/c['teA'])
  s.kstep+=1
  if getattr(s,'xnorm',None) is not None and s.kstep%200==0:   # 流经积深的异突触归一（每个后元的同类输入总量守恒：一处加深，别处相应变浅；Royer & Paré 2003；Chistiakova 等 2014）
   for mk,tot in s.xnorm:
    pp=s.post[mk];sm=np.bincount(pp,s.wX[mk]*s.gconn[mk],minlength=s.N);f=np.where(sm[pp]>0,tot[pp]/np.maximum(sm[pp],1e-12),1.);s.wX[mk]*=f
  if s.plastic and s.kstep%s.NSUB==0:                   # GB rule per contact, every NSUB steps
   cc=s.wc*np.repeat(s.Cc,K)+s.cVn[s.cpost];Hp=cc>p.thp;Hd=cc>p.thd;r=s.rho;D=dt*s.NSUB
   drift=(-r*(1-r)*(.5-r)+p.gp*(1-r)*Hp-p.gd*r*Hd)/p.tau
   noise=p.sig*np.sqrt((Hp+Hd)*D/p.tau)*s.rng.standard_normal(len(r))
   s.rho=r+D*drift+noise
   if getattr(s,'het',False) and s.kstep%s.hetN==0:                      # 异突触可塑（Royer & Paré 2003；Chistiakova & Volgushev 2014）：
    r=s.rho;m=s.hmask;Nn=len(s.V)                       #  同一后元上，可塑兴奋输入之总量不超初值；超出部分由本窗未增强的输入按比例分担减弱
    pot=m&((r-s.rprev)>s.hetthr);S=np.bincount(s.cpost[m],r[m],Nn);ex=np.maximum(0.,S-s.S0)
    np_=m&~pot;Snp=np.bincount(s.cpost[np_],r[np_],Nn);fr=np.clip(ex/np.maximum(Snp,1e-9),0.,s.hetmax)
    r[np_]*=1.-fr[s.cpost[np_]];s.rho=r;s.rprev=r.copy()
   s._refreshW()
  f=np.where(s.V>=VPK)[0]
  if len(f):
   fi=f[s.ip[f]]
   if len(fi):s.dVT[fi]+=s.etaIP*(s.dVTmin-s.dVT[fi])
   s.V[f]=s.Vr;s.w1[f]+=np.broadcast_to(s.b1,s.V.shape)[f];s.ca[f]+=1.;s.ref[f]=REF;s.bA[f]+=1.;s.yE[f]+=1.
   if s.istdp and s.irule=='vogels':
    hi=np.where(s.inh&np.isin(s.post,f))[0]
    if len(hi):s.wI[hi]=np.clip(s.wI[hi]+s.etaI*s.yI[hi],0.,s.wImax)
   s.cVn[f]+=(p.cao/p.cao_fit)*c['aV']*c['tv']*exp(1.)
   for i in f:s.spikes.append((t,i))
   if getattr(s,'modsrc',None) is not None:s.mod+=np.isin(f,s.modsrc).sum()/len(s.modsrc)
   if getattr(s,'msheet',None) is not None:
    for k_,src_ in enumerate(s.modsrcs):s.modv[k_]+=np.isin(f,src_).sum()/len(src_)   # 2026-12-09 两回路同场：第三因子按回路分属（各回路各有其学之第三因子）
   if getattr(s,'igate',False):fk_=s.igk[f];fk_=fk_[fk_>=0];np.add.at(s.gI,fk_,1.) if len(fk_) else None   # 维之发放入本门之迹
   if getattr(s,'reres',False):fr_=f[s.isxd[f]];np.add.at(s.rtr,s.ncolp[fr_],1.) if len(fr_) else None
   if getattr(s,'iapass',False):fx_=f[s.isxr[f]];np.add.at(s.ptr,s.ncolp[fx_],1.) if len(fx_) else None
   if getattr(s,'lmod',False):fq=f[s.isq[f]];np.add.at(s.Pq,s.mcol[fq],s.alphaPq) if len(fq) else None
   out=np.where(np.isin(s.pre,f))[0]
   if len(out):
    ks=np.round((t+s.dl[out])/dt).astype(np.int64)
    for k in np.unique(ks):s.queue.setdefault(int(k),[]).extend(out[ks==k].tolist())
  s.t+=dt
from adex import GL,EL,VPK,REF,EK
ENA=55.
