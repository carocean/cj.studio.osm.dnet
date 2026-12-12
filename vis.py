"""视域初成 v1（作者 2026-11-26：刚睁眼的婴儿；运动在先、静止在后；b 由 e、a、d 相互势引，不设想功能）。
一维视网膜条 L 个位置（非环，两端为暗区）。组织：e 感受层；b 普通兴奋场；d 普通抑制元（GABA_A＋GABA_B）；a 起搏元（源动）。
初始连接：一律按距离衰减的高斯核随机连接（不接环抑、不逐列映射、不设高阈）。
可塑：e→b、b→d 兴奋流经加深（wX，按后元近期放电）；d→e 抑制流经加深（wI flow）；三者同受源动第三因子 mod 调制，不用时回落。
钙规则 GB 不启用（ρ 固定 0.5）。"""
import numpy as np,net_red3 as nr
DT=0.05
def build(seed,L=40,nE=6,nB=4,nD=3,nA=10,
          sEB=4.,sBB=2.,sBD=4.,sDE=6.,sEE=1.5,pEB=0.5,pBB=0.3,pBD=0.6,pDE=0.4,pEE=0.3,pAB=0.4,pAA=0.6,
          gEB=3.,gBB=0.5,gBD=3.,gDE=60.,gEE=0.3,gAB=1.,gGB=0.1,GP=0.012,
          etaX=0.05,tauX=60000.,thX=0.,etaF=0.02,tauF=20000.,tauM=100.,topo='topo',plast=True,src=True,irule='flow',thI=0.3,Vlo=-58.,kdI=1.,tf=True,ditch=False,nQ=0,nIQ=2,sBQ=2.,pBQ=0.5,pBI=0.5,pIQ=0.6,gBQ=1.,gBI=1.,gIQA=0.,gIQB=0.05,pQA=0.3,gQA=1.,GPA=None,qdiff=True,Ussa=0.,Tssa=20000.,gAA=1.,dVTA=0.,dVTQ=0.,qsrc='B',qinh=False,qann=None,lmod=False,alphaPq=0.5,tauPq=200.,etaFF=0.,tauFF=2000.,wFmax=4.,nX=0,dR=(1.,150.),dO=(200.,500.),pEX=0.6,gER=3.,gEO=3.,gRI=3.,gIX=60.,gXD=3.,pXD=0.8,dVTX=4.,pXA=0.3,gXA=8.,dVTRO=0.,xround=False,Tround=250.,gAX=3.,pAX=0.5,nNorm=0,gRN=2.,gNR=20.,pRN=0.3,etaFI=0.,tauFI=3000.,wIFmax=4.,uAX=0.,tAX=300.,dN=None,uXA=0.,tXA=3000.,fbound=False,kdF=1.,rfb=False,Kr=1.,tauR=300.,rsel='NF',zj=None,pg=None):
  rng=np.random.default_rng(seed)
  E=np.arange(L*nE);B=E[-1]+1+np.arange(L*nB);D=B[-1]+1+np.arange(L*nD);A=D[-1]+1+np.arange(nA);N=A[-1]+1
  Q=np.arange(N,N+L*nQ);IQ=np.arange(N+L*nQ,N+L*nQ+(L*nIQ if nQ else 0));N=N+len(Q)+len(IQ)
  # 经验片（容与·叠消差）：R＝近片累合（e 经 dR 毫秒内各异的延时汇入），O＝远片累合（dO 毫秒）；IR、IO 为抑制中继；DN＝近减远、DF＝远减近（双向消差），剩差出口即偏流
  XR,XO,XIR,XIO,XDN,XDF=[np.arange(N+i*L*nX,N+(i+1)*L*nX) for i in range(6)];N=N+6*L*nX
  XN=np.arange(N,N+nNorm);N=N+nNorm
  # 知焦（2026-11-29 作者 07:11）：Z＝局部知焦元（中心兴奋、周边经 ZI 抑制，须与源动重合才亮，即每轮一次聚焦读数）；GN＝唯一一路的增益元（受本轮聚焦之兴奋、受前几轮聚焦经 GI 延时之抑制）——比清不比差，出之于唯一；GN→源动
  zp=dict(nZ=2,nG=12,pEZ=0.8,gEZ=6.,gEZI=6.,pZI=0.8,ann=(2,6),gZIZ=8.,pAZ=0.5,gAZ=10.,dVTZ=14.,pZG=0.5,gZG=3.,dZG=(1.,15.),pZGI=0.5,gZGI=3.,dZO=(150.,600.),dGA=None,dAZ=None,zgB=False,nZW=0,pZZ=0.3,gZZ=2.,pZW=0.3,gZW=2.,pWZ=0.6,gWZ=6.,nZN=0,pEZN=0.3,gEZN=2.,pZNZ=0.6,gZNZ=8.,gGIG=6.,dVTG=6.,dVTGI=4.,pGA=0.5,gGA=4.)
  ZJ=zj is not None
  if ZJ:zp.update(zj)
  nZ=zp['nZ'] if ZJ else 0
  Z=np.arange(N,N+L*nZ);ZI=np.arange(N+L*nZ,N+2*L*nZ);N=N+2*L*nZ
  GN=np.arange(N,N+(zp['nG'] if ZJ else 0));GI=np.arange(GN[-1]+1 if len(GN) else N,(GN[-1]+1 if len(GN) else N)+(zp['nG'] if ZJ else 0));N=N+len(GN)+len(GI)   # 归一池：随近片总亮而抑全体近片——比的是形，不是亮度   # 知止（方案A）：q 为意图侧受者；iq 为其慢抑制中继
  ZN=np.arange(N,N+(zp["nZN"] if ZJ else 0));N=N+len(ZN)
  ZW=np.arange(N,N+(zp['nZW'] if ZJ else 0));N=N+len(ZW)
  # 感知经验回路·就地长出（2026-11-29 作者 16:49—16:53）：方位经验回路（pe 粗读 e → pb 方位靶 ← a；pb→pd→pe 抑周，与最小动路同形）；视觉经验场容与（e→di 迟滞抑制→b，叠消差）；毛塞（pb 开合本列 e→b）；意向待靶（b→a）
  gp=dict(nPE=2,nPB=2,nPD=2,nDI=2,sEPE=3.,pEPE=0.6,gEPE=1.5,sPEPB=2.,pPEPB=0.5,gPEPB=1.5,pAPB=None,gAPB=None,sPBPD=None,pPBPD=None,gPBPD=None,sPDPE=None,pPDPE=None,gPDPE=None,pEDI=0.5,gEDI=1.5,sDIB=None,pDIB=0.5,gDIB=2.,dDI=(150.,600.),pBA=0.05,gBA=2.,dBA=None,gate=True,g0=0.2,Kg=3.,tauG=200.,pPBG=0.5,ba=True,dib=False,gtag='ER',xb=True,pXB=0.5,gXB=2.,pPBPB=0.5,gPBPB=2.,ann=(2,8),pPDPB=0.6,gPDPB=4.,nPI=0,pEPI=0.6,gEPI=2.,annI=(2,6),pPIPE=0.6,gPIPE=6.,dVTPE=0.,dVTPB=0.,xnorm=None,nSM=0,pESM=0.6,gESM=1.,etaS=0.05,fSmax=6.,tauS=3000.,pSMR=0.8,gSMR=6.,gpow=1.,nPW=0,pPBPW=0.5,gPBPW=2.,pPWPB=0.6,gPWPB=4.,pPBA=0.0,gPBA=3.,uPBA=0.8,tPBA=2000.,gmaxp=0.,nET=0,pEET=0.8,gEET=3.,uEET=0.9,tEET=1500.,dVTET=6.,pETA=0.3,gETA=4.,nSM2=0,nZ2=0,pEZ2=0.8,gEZ2=10.,pEZI2=0.8,gEZI2=6.,annZ=(2,6),pZIZ2=0.8,gZIZ2=30.,pAZ2=0.5,gAZ2=4.,dAZ2=(100.,250.),dVTZ2=12.,nG2=12,pZG2=0.5,gZG2=16.,dZG2=(1.,15.),pZGI2=0.5,gZGI2=16.,dZO2=(150.,600.),gGIG2=6.,dVTG2=6.,dVTGI2=4.,pGA2=0.5,gGA2=10.,dGA2=(150.,250.),nEF=0,pPBEF=0.8,gPBEF=6.,pAEF=0.5,gAEF=3.,dVTEF=8.,nFX=0,rFX=2,pPBFX=0.8,gPBFX=4.,pFXEF=0.8,gFXEF=20.,dVTFX=4.,nEI=0,pEFEF=0.6,gEFEF=4.,pEFEI=0.8,gEFEI=4.,pEIEF=0.6,gEIEF=20.,annE=(2,12),nIA=0,pAIA=0.3,gAIA=3.,pXIA=0.5,gXIA=3.,pIAIA=0.5,gIAIA=3.,pIAII=0.8,gIAII=4.,pIIIA=0.6,gIIIA=20.,annIA=(2,12),pIAG=0.8,dVTIA=6.,pXREF=0.5,gXREF=0.,iapass=False,Kp=2.,tauP=300.,pPBIA=0.0,gPBIA=3.,reres=False,Krr=0.5,tauRR=500.,nFI=0,pAFI=0.8,gAFI=3.,pFIA=0.8,gFIA=6.,aalaw=False,xag=False,nSP=0,nSPI=2,pESP=0.6,gESP=3.,pBSPI=0.8,gBSPI=4.,pSPISP=0.8,gSPISP=20.,pSPB=0.6,gSPB=4.,pSPD=0.0,gSPD=4.,dVTSP=4.,chan=False,etaC=0.5,tauC=3000.,wCmax=3.,step1=False)
  PG=pg is not None
  if PG:gp.update(pg)
  _n=lambda k:(L*gp[k] if PG else 0)
  PE=np.arange(N,N+_n('nPE'));N+=len(PE);PB=np.arange(N,N+_n('nPB'));N+=len(PB);PD=np.arange(N,N+_n('nPD'));N+=len(PD);DI=np.arange(N,N+_n('nDI'));N+=len(DI);PI=np.arange(N,N+_n('nPI'));N+=len(PI);SM=np.arange(N,N+_n('nSM'));N+=len(SM);PW=np.arange(N,N+(gp['nPW'] if PG else 0));N+=len(PW);ET=np.arange(N,N+_n('nET'));N+=len(ET);SM2=np.arange(N,N+_n('nSM2'));N+=len(SM2)
  Z2=np.arange(N,N+_n('nZ2'));N+=len(Z2);ZI2=np.arange(N,N+_n('nZ2'));N+=len(ZI2);_g2=(gp['nG2'] if (PG and gp['nZ2']) else 0);GN2=np.arange(N,N+_g2);N+=_g2;GI2=np.arange(N,N+_g2);N+=_g2
  EF=np.arange(N,N+_n('nEF'));N+=len(EF)
  FX=np.arange(N,N+(gp['nFX'] if PG else 0));N+=len(FX)
  EI=np.arange(N,N+_n('nEI'));N+=len(EI)
  IA=np.arange(N,N+_n('nIA'));N+=len(IA);II=np.arange(N,N+(L if len(IA) else 0));N+=len(II)
  FI=np.arange(N,N+(gp['nFI'] if PG else 0));N+=len(FI)
  SP=np.arange(N,N+_n('nSP'));N+=len(SP);SPI=np.arange(N,N+_n('nSPI') if len(SP) else N);N+=len(SPI)   # 靶之溢（内九：至靶或止或导）：sp 收本位之流，本位靶 b 经抑制元 spi 减之——合渠则收纳不溢；sp 之发即导
  # 动力环之负反馈（内八：负反馈闭环开边回路）：a→fi→a，使一次复走转数圈而自收
  # 意向域（意向组式第一）：IA 各维按方位排列，受源动驱动（A→IA 流经加深而成律），各维近兴远抑而相对生成（概率），第 p 维只开第 p 门（门对应），门后为既有调谐；II 为其抑制元
  # 效应场自身的胜者聚簇（上丘中层：近兴奋、远抑制），使爆发聚于一位
  # 注视元（上丘吻侧注视区/全暂停元之最简）：收中央方位靶，抑周边效应元——靶在中则住，靶在周则放
  # 效应场（最简：转睛）：按视网膜位排列的效应元，收方位靶（靶效应线）与源动（意向效应线）
  # 瞩位知焦：Z2 局部中心—周边知焦元（取样经毛塞），GN2 唯一一路增益元（本轮聚焦兴奋、前几轮经 GI2 延时抑）——比清不比差   # SM2：后加的 SOM 式适应元（接在末尾，便于就地续长）   # ET：e 的起变元（强抑压输入、高阈——只认大幅新变）   # PW：方位靶全局归一抑制池（随方位靶总量抑全体）   # PI：方位意象的前馈环抑（上丘浅层式中心—周边）   # 软胜者全取：知焦元局部互兴奋 + 随知焦总量抑全体之池——读集中度   # 知焦归一池：随全场总亮而抑知焦元——读形不读亮
  col=np.zeros(N,int);col[E]=E//nE;col[B]=(B-B[0])//nB;col[D]=(D-D[0])//nD;col[A]=-1
  if nQ:col[Q]=(Q-Q[0])//nQ;col[IQ]=(IQ-IQ[0])//nIQ
  if nX:
    for P_ in (XR,XO,XIR,XIO,XDN,XDF):col[P_]=(P_-P_[0])//nX
    if nNorm:col[XN]=-1
  if ZJ:col[Z]=(Z-Z[0])//nZ;col[ZI]=(ZI-ZI[0])//nZ;col[GN]=-1;col[GI]=-1;col[ZN]=-1;col[ZW]=-1
  if PG:
    col[PW]=-1
    if len(ET):col[ET]=(ET-ET[0])//gp['nET']
    if len(SM2):col[SM2]=(SM2-SM2[0])//gp['nSM2']
    if len(IA):col[IA]=(IA-IA[0])//gp['nIA'];col[II]=II-II[0]
    if len(SP):col[SP]=(SP-SP[0])//gp['nSP'];col[SPI]=(SPI-SPI[0])//gp['nSPI']
    if len(EI):col[EI]=(EI-EI[0])//gp['nEI']
    if len(FX):col[FX]=L//2
    if len(EF):col[EF]=(EF-EF[0])//gp['nEF']
    if len(Z2):col[Z2]=(Z2-Z2[0])//gp['nZ2'];col[ZI2]=(ZI2-ZI2[0])//gp['nZ2'];col[GN2]=-1;col[GI2]=-1
    for X_,k in ((PE,'nPE'),(PB,'nPB'),(PD,'nPD'),(DI,'nDI'),(PI,'nPI'),(SM,'nSM')):
      if len(X_):col[X_]=(X_-X_[0])//gp[k]
  pos=col.astype(float).copy()
  if topo=='perm':                                 # e 的输出完全打乱：e 元在 e→b 投射上的"位置"随机置换（信息不足对照）
    pe=rng.permutation(L);pos[E]=pe[col[E]]
  conns=[];tag=[]
  def add(P,Q,prob,name):
    pr=prob(P[:,None],Q[None,:]) if callable(prob) else np.full((len(P),len(Q)),prob)
    m=rng.random(pr.shape)<pr;i,j=np.nonzero(m);m2=P[i]!=Q[j];conns.append(np.c_[P[i][m2],Q[j][m2]]);tag.extend([name]*int(m2.sum()))
  gk=lambda p0,s,pp,qq:p0*np.exp(-(pp-qq)**2/(2*s*s))
  add(E,E,lambda p,q:gk(pEE,sEE,col[p],col[q]),'EE')
  if topo=='div':                                  # 局部对应＋发散汇聚：窄核一半＋宽核一半
    add(E,B,lambda p,q:gk(pEB*0.6,sEB*0.5,pos[p],col[q])+gk(pEB*0.25,sEB*2.5,pos[p],col[q]),'EB')
  else:add(E,B,lambda p,q:gk(pEB,sEB,pos[p],col[q]),'EB')
  add(B,B,lambda p,q:gk(pBB,sBB,col[p],col[q]),'BB')
  add(B,D,lambda p,q:gk(pBD,sBD,col[p],col[q]),'BD')
  add(D,E,lambda p,q:gk(pDE,sDE,col[p],col[q]),'DE')
  add(A,B,pAB,'AB');add(A,A,pAA,'AA')
  if nQ:
    add(B if qsrc=='B' else E,Q,lambda p,q:gk(pBQ,sBQ,col[p],col[q]),'BQ')   # q 读 b（或读 e：容与属经验场，内七）；标签沿用 'BQ'
    if qdiff:
      add(B if qsrc=='B' else E,IQ,lambda p,q:gk(pBI,sBQ,col[p],col[q]),'BI');add(IQ,Q,(lambda p,q:gk(pIQ,1.,col[p],col[q])) if qann is None else (lambda p,q:pIQ*((np.abs(col[p]-col[q])>=qann[0])&(np.abs(col[p]-col[q])<=qann[1]))),'IQ')   # qann：周边抑制环（知焦：中心兴奋、周边抑制，只对聚焦的 b 起反应）   # b 前态：经 iq 的慢抑制（GABA_B）
    add(Q,A,pQA,'QA')                                                   # q 激发源动 a
  if nX:
    loc=lambda p0:(lambda p,q:p0*(np.abs(col[p]-col[q])<=1))
    if xround:                                   # r2：按轮——R 由 e 与源动重合点亮；O＝R 延一轮（上一亮）
      add(E,XR,loc(pEX),'ER');add(A,XR,pAX,'AX');add(XR,XO,loc(0.8),'RO')
    else:add(E,XR,loc(pEX),'ER');add(E,XO,loc(pEX),'EO')
    add(XR,XIR,loc(0.8),'RI');add(XO,XIO,loc(0.8),'OI')
    add(XR,XDN,loc(pXD),'RD');add(XIO,XDN,loc(0.8),'IOD');add(XO,XDF,loc(pXD),'OD');add(XIR,XDF,loc(0.8),'IRD')
    add(XDN,A,pXA,'XA');add(XDF,A,pXA,'XA')
    if nNorm:add(XR,XN,pRN,'RN');add(XN,XR,pRN,'NR')                             # 剩差（偏流）至靶：导，带源动再发
  if ZJ:
    lc=lambda p0:(lambda p,q:p0*(np.abs(col[p]-col[q])<=1))
    an=lambda p0:(lambda p,q:p0*((np.abs(col[p]-col[q])>=zp['ann'][0])&(np.abs(col[p]-col[q])<=zp['ann'][1])))
    add(E,Z,lc(zp['pEZ']),'EZ');add(E,ZI,lc(zp['pEZ']),'EZI');add(ZI,Z,an(zp['pZI']),'ZIZ');add(B,Z,lc(zp['pAZ']),'AZ') if zp['zgB'] else add(A,Z,zp['pAZ'],'AZ')
    add(Z,GN,zp['pZG'],'ZG');add(Z,GI,zp['pZGI'],'ZGI');add(GI,GN,0.8,'GIG');add(GN,A,zp['pGA'],'GA')
    if len(ZW):add(Z,Z,lc(zp['pZZ']),'ZZ');add(Z,ZW,zp['pZW'],'ZW');add(ZW,Z,zp['pWZ'],'WZ')
    if len(ZN):add(E,ZN,zp['pEZN'],'EZN');add(ZN,Z,zp['pZNZ'],'ZNZ')
  if PG:
    dd=lambda p,q:np.abs(col[p]-col[q])
    add(E,PE,lambda p,q:gk(gp['pEPE'],gp['sEPE'],col[p],col[q]),'EPE');add(PE,PB,lambda p,q:gk(gp['pPEPB'],gp['sPEPB'],col[p],col[q]),'PEPB')
    add(A,PB,gp['pAPB'] if gp['pAPB'] is not None else pAB,'APB')
    add(PB,PD,lambda p,q:gk(gp['pPBPD'] or pBD,gp['sPBPD'] or sBD,col[p],col[q]),'PBPD');add(PD,PE,lambda p,q:gk(gp['pPDPE'] or pDE,gp['sPDPE'] or sDE,col[p],col[q]),'PDPE')
    if gp['dib']:add(E,DI,lambda p,q:gp['pEDI']*(dd(p,q)<=1),'EDI');add(DI,B,lambda p,q:gk(gp['pDIB'],gp['sDIB'] or sEB,col[p],col[q]),'DIB')
    if gp['ba']:add(B,A,gp['pBA'],'BA')
    if gp['gate']:add(PB,B,lambda p,q:gp['pPBG']*(dd(p,q)<=1),'PBG')
    add(PB,PB,lambda p,q:gp['pPBPB']*(dd(p,q)<=1),'PBPB');add(PD,PB,lambda p,q:gp['pPDPB']*((dd(p,q)>=gp['ann'][0])&(dd(p,q)<=gp['ann'][1])),'PDPB')   # 方位靶：局部互兴奋＋环形抑制（上丘式胜者全取）
    if gp['pPBA']>0:add(PB,A,gp['pPBA'],'PBA')   # 方位起变→源动：方位靶新起处经强抑压突触触发源动（只认新变，熟则耗竭；作者 11-28 08:32 认可之弱触发通路）
    if len(PW):add(PB,PW,gp['pPBPW'],'PBPW');add(PW,PB,gp['pPWPB'],'PWPB')
    if len(SM) and nX:add(E,SM,lambda p,q:gp['pESM']*(dd(p,q)<=1),'ESM');add(SM,XR,lambda p,q:gp['pSMR']*(dd(p,q)<=1),'SMR')
    if len(PI):add(E,PI,lambda p,q:gp['pEPI']*(dd(p,q)<=1),'EPI');add(PI,PE,lambda p,q:gp['pPIPE']*((dd(p,q)>=gp['annI'][0])&(dd(p,q)<=gp['annI'][1])),'PIPE')
    if gp['xb'] and nX:add(XDN,B,lambda p,q:gp['pXB']*(dd(p,q)<=1),'XB');add(XDF,B,lambda p,q:gp['pXB']*(dd(p,q)<=1),'XB')   # 毛尾：剩差（差分偏流）至经验靶 b
  if PG and len(ET):add(E,ET,lambda p,q:gp['pEET']*(np.abs(col[p]-col[q])==0),'EET');add(ET,A,gp['pETA'],'ETA')
  if PG and len(SM2) and nX:add(E,SM2,lambda p,q:gp['pESM']*(np.abs(col[p]-col[q])<=1),'ESM');add(SM2,XR,lambda p,q:gp['pSMR']*(np.abs(col[p]-col[q])<=1),'SMR')
  if PG and len(EF):add(PB,EF,lambda p,q:gp['pPBEF']*(np.abs(col[p]-col[q])<=1),'PBEF');add(A,EF,gp['pAEF'],'AEF')
  if PG and len(EI):
    _d=lambda p,q:np.abs(col[p]-col[q]);add(EF,EF,lambda p,q:gp['pEFEF']*(_d(p,q)<=1),'EFEF');add(EF,EI,lambda p,q:gp['pEFEI']*(_d(p,q)<=1),'EFEI');add(EI,EF,lambda p,q:gp['pEIEF']*((_d(p,q)>=gp['annE'][0])&(_d(p,q)<=gp['annE'][1])),'EIEF')
  if PG and len(IA):
    _d=lambda p,q:np.abs(col[p]-col[q]);add(A,IA,gp['pAIA'],'AIA');add(XDN,IA,lambda p,q:gp['pXIA']*(_d(p,q)<=0),'XIA');add(XDF,IA,lambda p,q:gp['pXIA']*(_d(p,q)<=0),'XIA')
    add(IA,IA,lambda p,q:gp['pIAIA']*(_d(p,q)<=1),'IAIA');add(IA,II,lambda p,q:gp['pIAII']*(_d(p,q)<=1),'IAII');add(II,IA,lambda p,q:gp['pIIIA']*((_d(p,q)>=gp['annIA'][0])&(_d(p,q)<=gp['annIA'][1])),'IIIA')
    add(IA,B,lambda p,q:gp['pIAG']*(_d(p,q)<=0),'IAG')
    if len(EF):add(XR,EF,lambda p,q:gp['pXREF']*(_d(p,q)<=1),'XREF')
  if PG and len(FX):add(PB,FX,lambda p,q:gp['pPBFX']*(np.abs(col[p]+0*col[q]-L//2)<=gp['rFX']),'PBFX');add(FX,EF,lambda p,q:gp['pFXEF']*(np.abs(col[q]+0*col[p]-L//2)>gp['rFX']),'FXEF')
  if PG and len(IA) and gp['pPBIA']>0:add(PB,IA,lambda p,q:gp['pPBIA']*(np.abs(col[p]-col[q])<=1),'PBIA')   # 显式重入（意向组式第七：重入诱发切换）：当前方位之显著重入意向域，经概率竞争而后由意向自身取门（置末，保前缀）
  if PG and len(FI):add(A,FI,gp['pAFI'],'AFI');add(FI,A,gp['pFIA'],'FIA')
  if PG and len(SP):
    _d=lambda p,q:np.abs(col[p]-col[q]);add(E,SP,lambda p,q:gp['pESP']*(_d(p,q)<=1),'ESP');add(B,SPI,lambda p,q:gp['pBSPI']*(_d(p,q)<=1),'BSPI');add(SPI,SP,lambda p,q:gp['pSPISP']*(_d(p,q)<=1),'SPISP');add(SP,B,lambda p,q:gp['pSPB']*(_d(p,q)<=1),'SPB')
    if gp['pSPD']>0:add(SP,D,lambda p,q:gp['pSPD']*(_d(p,q)<=1),'SPD')   # 靶调谐线直达调谐场（内九：导则直接激发调谐场而复调）
    # 靶调谐线：溢→本位靶，由 b→d→e 复调
  if PG and len(Z2):
    d_=lambda p,q:np.abs(col[p]-col[q])
    add(E,Z2,lambda p,q:gp['pEZ2']*(d_(p,q)<=1),'EZ2');add(E,ZI2,lambda p,q:gp['pEZI2']*(d_(p,q)<=1),'EZI2');add(ZI2,Z2,lambda p,q:gp['pZIZ2']*((d_(p,q)>=gp['annZ'][0])&(d_(p,q)<=gp['annZ'][1])),'ZIZ2');add(A,Z2,gp['pAZ2'],'AZ2')
    add(Z2,GN2,gp['pZG2'],'ZG2');add(Z2,GI2,gp['pZGI2'],'ZGI2');add(GI2,GN2,0.8,'GIG2');add(GN2,A,gp['pGA2'],'GA2')   # 起变触发源动（作者 11-28 08:32 认可之“只认 e 大幅变化的弱触发通路”；外源性注意捕获）
  conn=np.concatenate(conns);tag=np.array(tag)
  tr=np.array(['glutamate']*N,dtype=object);tr[D]='GABA'
  if nQ and qdiff:tr[IQ]='GABA'
  if nQ and qinh:tr[Q]='GABA'   # 方案B（知焦）：q 为抑制元，聚焦则抑源动
  if nX:tr[XIR]='GABA';tr[XIO]='GABA'
  if nNorm:tr[XN]='GABA'
  if PG:tr[PD]='GABA';tr[DI]='GABA';tr[PI]='GABA';tr[SM]='GABA';tr[PW]='GABA';tr[SM2]='GABA';tr[ZI2]='GABA';tr[GI2]='GABA';tr[FX]='GABA';tr[EI]='GABA';tr[II]='GABA';tr[FI]='GABA';tr[SPI]='GABA'
  if ZJ:tr[ZI]='GABA';tr[GI]='GABA';tr[ZN]='GABA';tr[ZW]='GABA'
  P=nr.Params();P.cao=1.8
  n=nr.Net(N,conn,P=P,seed=seed,plastic=False,transmitter=tr)
  n.intr[A]=(GP if GPA is None else GPA) if src else 0.
  for k,g in (('EE',gEE),('EB',gEB),('BB',gBB),('BD',gBD),('DE',gDE),('AB',gAB if src else 0.)):n.gconn[tag==k]=g
  if gGB>0 or (nQ and qdiff):
    mk=(tag=='DE')|(tag=='PDPE')|((tag=='IQ') if (nQ and qdiff) else False);n.enable_gabab(mk,1.)
    n.gbg[:]=np.where(np.isin(tag[n.gbi],['DE','PDPE']),gGB,gIQB)
  if lmod:                                       # 知焦（方案B）：q 的抑制渗入 b——突触前抑制 a→b，并使第三因子随列局部
    n.lmod=True;n.abm=(tag=='AB');n.mcol=np.maximum(col,0);n.Pq=np.zeros(L);n.modpos=np.zeros(L);n.tauPq=tauPq;n.alphaPq=alphaPq
    n.Nab=np.maximum(np.bincount(col[n.post[n.abm]],minlength=L),1).astype(float);n.isq=np.zeros(N,bool);n.isq[Q]=True
  if nX:
    if nNorm:n.gconn[tag=='RN']=gRN;n.gconn[tag=='NR']=gNR
    if dN is not None:                           # 近片累合：近片→剩差元与近片→抑制中继的延时分布于 dN（几次脉冲之内）
      rr=np.random.default_rng(seed+79)
      for k in ('RD','RI'):m=tag==k;n.dl[m]=rr.uniform(dN[0],dN[1],m.sum())
    if uXA>0:                                    # 剩差→源动 慢恢复递质耗竭：持续剩差耗弱之，剩差跃升方能再引
      if getattr(n,'Uc',None) is None:n.Uc=np.full(len(n.pre),P.U);n.trc=np.full(len(n.pre),P.trec)
      m=tag=='XA';n.Uc[m]=uXA;n.trc[m]=tXA
    if uAX>0:                                    # a→近片强压抑：每次脉冲只算一次定量点亮——近片记'亮在哪'，不记'亮多强'
      if getattr(n,'Uc',None) is None:n.Uc=np.full(len(n.pre),P.U);n.trc=np.full(len(n.pre),P.trec)
      m=tag=='AX';n.Uc[m]=uAX;n.trc[m]=tAX
    if xround:n.gconn[tag=='AX']=gAX;n.gconn[tag=='RO']=gEO;mro=tag=='RO';n.dl[mro]=np.random.default_rng(seed+78).uniform(dO[0],dO[1],mro.sum())   # 远片＝前几亮的累合（延时分布于 dO，覆盖轮距之变）
    for k,g in (('ER',gER),('EO',gEO),('RI',gRI),('OI',gRI),('RD',gXD),('OD',gXD),('IOD',gIX),('IRD',gIX),('XA',gXA)):n.gconn[tag==k]=g
    r=np.random.default_rng(seed+77);m=tag=='ER';n.dl[m]=r.uniform(dR[0],dR[1],m.sum());m=tag=='EO';n.dl[m]=r.uniform(dO[0],dO[1],m.sum()) if m.any() else n.dl[m]
    n.dVT[XDN]=dVTX;n.dVT[XDF]=dVTX;n.dVT[XR]=dVTRO;n.dVT[XO]=dVTRO   # 经验片元高阈：只随 e 的汇聚输入，不随背景噪声
  if ZJ:
    for k,g in (('EZ',zp['gEZ']),('EZI',zp['gEZI']),('ZIZ',zp['gZIZ']),('AZ',zp['gAZ']),('ZG',zp['gZG']),('ZGI',zp['gZGI']),('GIG',zp['gGIG']),('GA',zp['gGA']),('EZN',zp['gEZN']),('ZNZ',zp['gZNZ']),('ZZ',zp['gZZ']),('ZW',zp['gZW']),('WZ',zp['gWZ'])):n.gconn[tag==k]=g
    rz=np.random.default_rng(seed+81);m=tag=='ZG';n.dl[m]=rz.uniform(zp['dZG'][0],zp['dZG'][1],m.sum());m=tag=='ZGI';n.dl[m]=rz.uniform(zp['dZO'][0],zp['dZO'][1],m.sum())
    n.dVT[Z]=zp['dVTZ'];
    if zp['dAZ']:m=tag=='AZ';n.dl[m]=rz.uniform(zp['dAZ'][0],zp['dAZ'][1],m.sum())
    if zp['dGA']:m=tag=='GA';n.dl[m]=rz.uniform(zp['dGA'][0],zp['dGA'][1],m.sum())
    n.dVT[GN]=zp['dVTG'];n.dVT[GI]=zp['dVTGI']
  if PG:
    for k,g in (('EPE',gp['gEPE']),('PEPB',gp['gPEPB']),('APB',gp['gAPB'] if gp['gAPB'] is not None else (gAB if src else 0.)),('PBPD',gp['gPBPD'] or gBD),('PDPE',gp['gPDPE'] or gDE),('EDI',gp['gEDI']),('DIB',gp['gDIB']),('BA',gp['gBA']),('PBG',0.),('PBPB',gp['gPBPB']),('PDPB',gp['gPDPB']),('XB',gp['gXB']),('EPI',gp['gEPI']),('PIPE',gp['gPIPE']),('ESM',gp['gESM']),('SMR',gp['gSMR']),('PBPW',gp['gPBPW']),('PWPB',gp['gPWPB']),('PBA',gp['gPBA']),('EET',gp['gEET']),('ETA',gp['gETA']),('EZ2',gp['gEZ2']),('EZI2',gp['gEZI2']),('ZIZ2',gp['gZIZ2']),('AZ2',gp['gAZ2']),('ZG2',gp['gZG2']),('ZGI2',gp['gZGI2']),('GIG2',gp['gGIG2']),('GA2',gp['gGA2']),('PBEF',gp['gPBEF']),('AEF',gp['gAEF']),('PBFX',gp['gPBFX']),('FXEF',gp['gFXEF']),('EFEF',gp['gEFEF']),('EFEI',gp['gEFEI']),('EIEF',gp['gEIEF']),('AIA',gp['gAIA']),('XIA',gp['gXIA']),('IAIA',gp['gIAIA']),('IAII',gp['gIAII']),('IIIA',gp['gIIIA']),('IAG',0.),('XREF',gp['gXREF']),('PBIA',gp['gPBIA']),('AFI',gp['gAFI']),('FIA',gp['gFIA']),('ESP',gp['gESP']),('BSPI',gp['gBSPI']),('SPISP',gp['gSPISP']),('SPB',gp['gSPB']),('SPD',gp['gSPD'])):n.gconn[tag==k]=g
    n.dVT[PE]+=gp['dVTPE'];n.dVT[PB]+=gp['dVTPB']
    if gp['xnorm']:n.xnorm_tags=list(gp['xnorm']);n.xnorm_uni=bool(gp.get('xuni',False))
    if len(SM) or len(SM2):mm=np.nonzero(tag=='ESM')[0];n.ssa=True;n.smm=(tag=='ESM');n.smi=np.full(len(tag),-1);n.smi[mm]=np.arange(len(mm));n.fS=np.zeros(len(mm));n.etaS=gp['etaS'];n.fSmax=gp['fSmax'];n.tauS=gp['tauS']
    rp=np.random.default_rng(seed+91);m=tag=='DIB';n.dl[m]=rp.uniform(gp['dDI'][0],gp['dDI'][1],m.sum())
    if gp['pPBA']>0:
      if getattr(n,'Uc',None) is None:n.Uc=np.full(len(n.pre),P.U);n.trc=np.full(len(n.pre),P.trec)
      m=tag=='PBA';n.Uc[m]=gp['uPBA'];n.trc[m]=gp['tPBA']
    if len(ET):
      if getattr(n,'Uc',None) is None:n.Uc=np.full(len(n.pre),P.U);n.trc=np.full(len(n.pre),P.trec)
      m=tag=='EET';n.Uc[m]=gp['uEET'];n.trc[m]=gp['tEET'];n.dVT[ET]+=gp['dVTET']
    if len(EF):n.dVT[EF]+=gp['dVTEF']
    if len(FX):n.dVT[FX]+=gp['dVTFX']
    if len(IA):n.dVT[IA]+=gp['dVTIA']
    if len(Z2):
      rz2=np.random.default_rng(seed+83)
      for k_,dd_ in (('AZ2',gp['dAZ2']),('ZG2',gp['dZG2']),('ZGI2',gp['dZO2']),('GA2',gp['dGA2'])):m=tag==k_;n.dl[m]=rz2.uniform(dd_[0],dd_[1],m.sum())
      n.dVT[Z2]=gp['dVTZ2'];n.dVT[GN2]=gp['dVTG2'];n.dVT[GI2]=gp['dVTGI2']
    if gp['dBA']:m=tag=='BA';n.dl[m]=rp.uniform(gp['dBA'][0],gp['dBA'][1],m.sum())
    if gp['gate']:n.pgate=True;n.pgm=np.isin(tag,['PBG','IAG']);n.ebm=np.isin(tag,gp['gtag'] if isinstance(gp['gtag'],(list,tuple)) else [gp['gtag']]);n.ncolp=np.maximum(col,0);n.gtr=np.zeros(L);n.g0=gp['g0'];n.Kg=gp['Kg'];n.gpow=gp['gpow'];n.gmaxp=gp['gmaxp'];n.tauG=gp['tauG'];n.ebcol=n.ncolp[n.post[n.ebm]]
  if etaFI>0:n.wIF=np.zeros(len(n.pre));n.etaFI=etaFI;n.tauFI=tauFI;n.wIFmax=wIFmax   # d→e 边界律快分量：只压周边、放开中心
  if etaFF>0:n.fmask=(tag=='BD');n.wF=np.zeros(len(n.pre));n.etaFF=etaFF;n.tauFF=tauFF;n.wFmax=wFmax;n.fbound=fbound;n.kdF=kdF
  if rfb:n.rfb=True;n.rxa=(tag=='XA')&(np.isin(n.pre,XDN) if rsel=='N' else True);n.ncol=np.maximum(col,0);n.rres=np.zeros(L);n.Kr=Kr;n.tauR=tauR   # b→d 快分量
  if gAA!=1.:n.gconn[tag=='AA']=gAA
  if dVTA:n.dVT[A]=dVTA
  if nQ and dVTQ:n.dVT[Q]=dVTQ
  if nQ:
    for k,g in (('BQ',gBQ),('QA',gQA)):n.gconn[tag==k]=g
    if qdiff:n.gconn[tag=='BI']=gBI;n.gconn[tag=='IQ']=gIQA
    if Ussa>0:                                   # b→q 慢适应：已流经之型在突触上留下耗竭（前态之沉积），重复同型则 q 弱，新型则 q 强（刺激特异性适应，Ulanovsky 2003/2004）
      n.Uc=np.full(len(n.pre),P.U);n.trc=np.full(len(n.pre),P.trec);m=tag=='BQ';n.Uc[m]=Ussa;n.trc[m]=Tssa
  n.xflow[:]=np.isin(tag,['EB','BD','AB','EPE','PEPB','APB','PBPD','BA','PBPB','XB','AIA']+(['AA'] if (pg or {}).get('aalaw') else []))   # a→b 亦流经加深：源动取得去向（作者 23:04）
  n.xmod=(~np.isin(tag,['EB','EPE'])) if ditch else None   # ditch：e→b 为沟，随用渐深、不受源动调制（第十四条）；a→b、b→d、d→e 为形，只在学时（源动在场）变
  n.etaX=etaX;n.tauX=tauX;n.thX=thX   # 2026-11-27 修：此前此句被注释吞掉，w1/w2 实际用的是基底默认值（etaX 0.05、tauX 60 s、thX 0）；默认值已改为实际所用值，以保 w2 可复现
  n.irule=irule;n.thI=thI;n.Vlo=Vlo;n.kdI=kdI;n.istdp=True;n.etaF=etaF;n.tauF=tauF
  n.gate=plast;n.modsrc=A if tf else None;n.mod=0.;n.tauM=tauM
  n._refreshW()
  if nE!=6:n.gconn[np.isin(n.pre,E)]*=6./nE   # 群体规模：e 每列元数变化时，自 e 出发的每条连接增益按 6/nE 缩放，后元收到的总驱动不变而所汇元数增多（群体平均）
  if PG and len(IA) and gp['iapass']:n.iapass=True;n.iam=(tag=='AIA');n.isxr=np.zeros(N,bool);n.isxr[XR]=True;n.ptr=np.zeros(L);n.Kp=gp['Kp'];n.tauP=gp['tauP']
  if PG and len(IA) and gp['reres']:n.reres=True;n.rem=(tag=='PBIA');n.isxd=np.zeros(N,bool);n.isxd[XDN]=True;n.isxd[XDF]=True;n.rtr=np.zeros(L);n.Krr=gp['Krr'];n.tauRR=gp['tauRR']
  if PG and gp['xag']:n.xagate=True;n.xam=(tag=='XA')   # 剩差→源动经毛塞（靶意向线由界门迎入）
  if PG and len(SP):n.dVT[SP]+=gp['dVTSP']
  if PG and gp['chan']:n.chan=True;n.cmask=(tag=='EB');n.wC=np.zeros(len(n.pre));n.etaC=gp['etaC'];n.tauC=gp['tauC'];n.wCmax=gp['wCmax']   # 等之浅痕：e→b 流经即加深之快层，数秒退回
  S=dict(SP=SP,SPI=SPI,FI=FI,IA=IA,II=II,EI=EI,FX=FX,EF=EF,Z2=Z2,ZI2=ZI2,GN2=GN2,GI2=GI2,SM2=SM2,ET=ET,PW=PW,SM=SM,PI=PI,PE=PE,PB=PB,PD=PD,DI=DI,Z=Z,ZI=ZI,GN=GN,GI=GI,N=N,M=L,L=L,E=E,B=B,D=D,A=A,Q=Q,IQ=IQ,XR=XR,XO=XO,XDN=XDN,XDF=XDF,col=col,pos=pos,tag=tag,cfg=dict(seed=seed,L=L,nE=nE,nB=nB,nD=nD,nA=nA,sEB=sEB,sBB=sBB,sBD=sBD,sDE=sDE,sEE=sEE,pEB=pEB,pBB=pBB,pBD=pBD,pDE=pDE,pEE=pEE,pAB=pAB,pAA=pAA,gEB=gEB,gBB=gBB,gBD=gBD,gDE=gDE,gEE=gEE,gAB=gAB,gGB=gGB,GP=GP,etaX=etaX,tauX=tauX,thX=thX,etaF=etaF,tauF=tauF,tauM=tauM,topo=topo,plast=plast,src=src,irule=irule,thI=thI,Vlo=Vlo,kdI=kdI,tf=tf,ditch=ditch,nQ=nQ,nIQ=nIQ,sBQ=sBQ,pBQ=pBQ,pBI=pBI,pIQ=pIQ,gBQ=gBQ,gBI=gBI,gIQA=gIQA,gIQB=gIQB,pQA=pQA,gQA=gQA,GPA=GPA,qdiff=qdiff,Ussa=Ussa,Tssa=Tssa,gAA=gAA,dVTA=dVTA,dVTQ=dVTQ,qsrc=qsrc,qinh=qinh,qann=qann,lmod=lmod,alphaPq=alphaPq,tauPq=tauPq,etaFF=etaFF,tauFF=tauFF,wFmax=wFmax,nX=nX,dR=dR,dO=dO,pEX=pEX,gER=gER,gEO=gEO,gRI=gRI,gIX=gIX,gXD=gXD,pXD=pXD,dVTX=dVTX,pXA=pXA,gXA=gXA,dVTRO=dVTRO,xround=xround,Tround=Tround,gAX=gAX,pAX=pAX,nNorm=nNorm,gRN=gRN,gNR=gNR,pRN=pRN,etaFI=etaFI,tauFI=tauFI,wIFmax=wIFmax,uAX=uAX,tAX=tAX,dN=dN,uXA=uXA,tXA=tXA,fbound=fbound,kdF=kdF,rfb=rfb,Kr=Kr,tauR=tauR,rsel=rsel,zj=zj,pg=pg))
  return n,S

class World:
  """睁眼的外入：视野段 [w0,w1) 有起伏背景光（时空平滑的 OU）；不定时出现亮度变化大的斑，随机方向、随机快慢漂移。两端暗区只有背景噪声。"""
  def __init__(s,S,seed,w0=6,w1=34,lum=0.15,flu=0.10,tauO=50.,rate=1.0,amp=0.4,sw=2.,speeds=(5.,15.,40.),dur=(500.,1500.),upd=1.0):
    s.S=S;s.rng=np.random.default_rng(seed);s.L=S['L'];s.w0,s.w1=w0,w1;s.lum,s.flu,s.tauO=lum,flu,tauO;s.rate,s.amp,s.sw=rate,amp,sw
    s.speeds,s.dur,s.upd=speeds,dur,upd;s.o=np.zeros(s.L);s.blobs=[];s.tl=-1e9;s.cache=np.zeros(S['N']);s.ce=S['col'][S['E']];s.log=[]
    s.win=np.zeros(s.L);s.win[w0:w1]=1.
  def light(s,t):
    dt=s.upd;s.o+= -s.o*dt/s.tauO+np.sqrt(2*dt/s.tauO)*s.rng.standard_normal(s.L)
    sm=np.convolve(s.o,np.exp(-np.arange(-4,5)**2/(2*1.5**2)),'same')/2.0
    I=s.win*(s.lum+s.flu*sm)
    if s.rng.random()<s.rate*dt/1000.:
      v=s.rng.choice(s.speeds)*s.rng.choice([-1,1]);x=s.rng.uniform(s.w0+2,s.w1-2);d=s.rng.uniform(*s.dur)
      s.blobs.append([x,v,t,t+d]);s.log.append((round(t,1),round(x,2),v,round(d,1)))
    x=np.arange(s.L);nb=[]
    for b in s.blobs:
      if t>b[3]:continue
      b[0]+=b[1]*dt/1000.
      if b[0]<s.w0 or b[0]>s.w1-1:b[1]=-b[1];b[0]=min(max(b[0],s.w0),s.w1-1)
      I=I+s.win*s.amp*np.exp(-(x-b[0])**2/(2*s.sw**2));nb.append(b)
    s.blobs=nb;return I
  def __call__(s,t):
    if t-s.tl>=s.upd:s.tl=t;s.cache[s.S['E']]=s.light(t)[s.ce]
    return s.cache

def run(n,S,T,noise,inp=None,sigma=1.5,mu=0.3):
  import os
  if os.environ.get('DNET'):                       # 2026-12-11 事件驱动写法（同模型同方程；逐脉冲等价检验已过；见 dnet.py）
    import dnet;return dnet.run(n,S,T,noise,inp,sigma,mu)
  if os.environ.get('CNET'):                       # 2026-12-09 C 步进（同模型同方程，逐脉冲等价检验已过；见 cnet.py）
    import cnet;return cnet.run(n,S,T,noise,inp,sigma,mu)
  t1=n.t+T
  while n.t<t1-1e-9:
    if S.get('Nb') and S['Nb']<S['N']:I=mu+sigma*np.concatenate([noise.standard_normal(S['Nb']),noise.standard_normal(S['N']-S['Nb'])])   # 就地续长：原有细胞的噪声序列与原样续跑一致
    else:I=mu+sigma*noise.standard_normal(S['N'])
    if inp is not None:
      v=inp(n.t) if callable(inp) else inp
      if v is not None:I=I+v
    n.step(DT,I)
def prof(sp,S,idx,t0,t1):
  f=sp[(sp[:,0]>=t0)&(sp[:,0]<t1)];f=f[np.isin(f[:,1],idx)];c=S['col'][f[:,1].astype(int)]
  return np.bincount(c,minlength=S['L'])/(len(idx)/S['L'])/((t1-t0)/1000)
def sdw(offs,w):
  """以权重 w 计的偏移标准差（扣除均匀底：用 |off|>8 的密度作底）"""
  offs=np.asarray(offs);h,_=np.histogram(offs,bins=np.arange(-15.5,16.5,1.));c=np.arange(-15,16)
  base=np.median(h[np.abs(c)>=10]);p=np.maximum(h-base,0)
  return float(np.sqrt((p*c**2).sum()/max(p.sum(),1e-9))),h
