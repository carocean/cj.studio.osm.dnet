/* cnet.c —— net_red3.Net.step 之 C 写法（2026-12-09）。同一模型、同一方程、同一运算次序；只换实现以提速。
   仅支持实际所用之设置：chan、pgate(gmaxp)、igate、xflow/xmod、msheet、wF(fbound)、irule bound/flow、GABA_B、xnorm；
   lmod/rfb/xagate/reres/iapass/ssa/het/wIF/plastic/ip 一律不支持（Python 侧断言为关）。 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <xmmintrin.h>
#include <pmmintrin.h>
typedef int64_t I64;
typedef struct{
  int N,M,L,nGB,nG,nsheet,nxn;
  double dt,t,mod,tauM;I64 kstep;
  /* 细胞 */
  double *V,*u,*w1,*ca,*ref,*bA,*yE,*intr,*dVT,*cVn;
  /* 连接 */
  I64 *pre,*post;double *x,*Uc,*trc,*gconn,*wX,*wF,*wC,*wI,*yI,*dl,*Ac,*nr,*nd,*e1,*e2,*Cc,*Gc,*Wc;
  uint8_t *inh,*xflow,*xmod,*fmask,*cmask,*pgm,*ebm,*iax;
  /* 毛塞 */
  int pgate;I64 *ncolp;double *gtr,g0,gmaxp,tauG;
  /* 欲门 */
  int igate;I64 *igc,*igk;double *gI,*pI,ig0,iKg,tauIG,tauIP2,iKp;
  int rgate;uint8_t *rgm;I64 *rgc;double *rT,rKr,tauRT;
  /* GABA_B */
  I64 *gbi,*gbpos;uint8_t *gbm;double *Rb,*Gb,*gbg;
  /* 第三因子 */
  int has_modsrc,has_msheet,has_xmod;uint8_t *srcmark;double srclen;I64 *msheet;double *modv;uint8_t *sheetmark;double *sheetlen;
  /* 等之浅痕 */
  int chan;double etaC,wCmax,tauC;
  /* 流经加深 */
  int gate;double etaX,thX,wXmax,tauX;int has_em;double *etaXm,*tauXv;
  int has_wF,fbound;double etaFF,wFmax,kdF,tauFF,Vlo,thI;
  int irule;/*1 bound 2 flow 0 other*/int istdp;double etaF,wImax,kdI,tauF;
  /* xnorm */
  I64 *xnptr,*xnidx;double *xntot;I64 *xntotptr;
  /* 出连接 CSR */
  I64 *outptr,*outidx;
  /* 参数 */
  double gA,gN,gG,Egaba,tA,tG,U,K,kca,nrm,trN,tdN,tb,Ae,Ab,aN,tau_c,tau_v,teA,aV,tv;
  double GL,EL,VPK,REF,EK,ENA,C,VT,DT,Vr,a1,tw1,b1,gSK,tca,Kh,nh;
  /* 队列（环） */
  int R;I64 *qkey;int *qn,*qcap;I64 **qb;
  /* 脉冲输出 */
  int nsp,capsp;double *spt;I64 *spi;
  /* 工作区 */
  double *scale,*rel,*Isyn,*sm;I64 *outbuf;int outcap;
} Net;
static void qpush(Net*s,I64 key,I64 c){int r=(int)(((key%s->R)+s->R)%s->R);
  if(s->qn[r]==0)s->qkey[r]=key;
  if(s->qn[r]>=s->qcap[r]){s->qcap[r]=s->qcap[r]?2*s->qcap[r]:64;s->qb[r]=realloc(s->qb[r],sizeof(I64)*s->qcap[r]);}
  s->qb[r][s->qn[r]++]=c;}
Net* cn_new(void){Net*s=calloc(1,sizeof(Net));return s;}
void cn_qinit(Net*s,int R){s->R=R;s->qkey=calloc(R,sizeof(I64));s->qn=calloc(R,sizeof(int));s->qcap=calloc(R,sizeof(int));s->qb=calloc(R,sizeof(I64*));}
void cn_qpush(Net*s,I64 key,I64 c){qpush(s,key,c);}
int cn_qsize(Net*s,int r){return s->qn[r];}
I64 cn_qkey(Net*s,int r){return s->qkey[r];}
I64* cn_qbuf(Net*s,int r){return s->qb[r];}
void cn_qclear(Net*s,int r){s->qn[r]=0;}
void cn_work(Net*s){s->scale=malloc(sizeof(double)*s->M);s->rel=malloc(sizeof(double)*s->M);s->Isyn=malloc(sizeof(double)*s->N);s->sm=malloc(sizeof(double)*s->N);s->outcap=1024;s->outbuf=malloc(sizeof(I64)*s->outcap);s->capsp=1<<16;s->spt=malloc(sizeof(double)*s->capsp);s->spi=malloc(sizeof(I64)*s->capsp);}
static double Mof(Net*s,I64 i){return s->has_msheet? s->modv[s->msheet[i]] : s->mod;}
static int cmpI(const void*a,const void*b){I64 x=*(I64*)a,y=*(I64*)b;return x<y?-1:x>y;}
/* 跑 nstep 步；Iext 为 nstep×N 之外入（含噪声），逐步取 */
int cn_ftz=1;
int cn_run(Net*s,int nstep,const double*Iext){
  unsigned int csr0=_mm_getcsr();if(cn_ftz)_mm_setcsr(csr0|0x8040);   /* 可选：近零非规格数冲零（只影响 1e-308 以下之量） */
  int N=s->N;double dt=s->dt;s->nsp=0;
  const double E20=exp(-dt/20.);
  for(int st=0;st<nstep;st++){
    const double*I=Iext+(size_t)st*N;double t=s->t;
    I64 key=(I64)rint(t/dt);int r=(int)(((key%s->R)+s->R)%s->R);
    if(s->qn[r]>0 && s->qkey[r]==key){
      int nm=s->qn[r];I64*m=s->qb[r];double*scale=s->scale,*rel=s->rel;
      for(int a=0;a<nm;a++){I64 c=m[a];double Uc=s->Uc[c];double rl=Uc*s->x[c];rel[a]=rl;}
      for(int a=0;a<nm;a++){I64 c=m[a];s->x[c]-=rel[a];}
      for(int a=0;a<nm;a++){I64 c=m[a];scale[a]=rel[a]/s->Uc[c]*s->gconn[c]*(s->wX[c]+s->wF[c]);}
      if(s->chan)for(int a=0;a<nm;a++){I64 c=m[a];if(s->cmask[c])scale[a]=scale[a]*(1.+s->wC[c]);}
      if(s->pgate){
        for(int a=0;a<nm;a++){I64 c=m[a];if(s->pgm[c])s->gtr[s->ncolp[s->post[c]]]+=1.;}
        int any=0;for(int a=0;a<nm;a++)if(s->ebm[m[a]]){any=1;break;}
        if(any){double mx=s->gtr[0];for(int k=1;k<s->L;k++)if(s->gtr[k]>mx)mx=s->gtr[k];
          for(int a=0;a<nm;a++){I64 c=m[a];if(s->ebm[c]){double gr=s->gtr[s->ncolp[s->post[c]]]/(mx+1e-6);double ge=s->g0+(1.-s->g0)*pow(gr,s->gmaxp);scale[a]=scale[a]*ge;}}}
      }
      if(s->igate)for(int a=0;a<nm;a++){I64 c=m[a];I64 k=s->igc[c];if(k>=0){double q=s->gI[k]/s->iKg;if(q>1.)q=1.;double ge=s->ig0+(1.-s->ig0)*(q*q);scale[a]=scale[a]*ge;s->pI[k]+=ge;}}
      if(s->rgate){for(int a=0;a<nm;a++){I64 c=m[a];if(s->rgm[c])s->rT[s->igk[s->post[c]]]+=s->wX[c];}
        for(int a=0;a<nm;a++){I64 c=m[a];I64 k=s->rgc[c];if(k>=0){double q=s->rT[k]/s->rKr;scale[a]=scale[a]*(q*q/(1.+q*q));}}}
      if(s->chan)for(int a=0;a<nm;a++){I64 c=m[a];if(s->cmask[c]){double y=s->yE[s->post[c]]-s->thX;if(y<0)y=0;s->wC[c]+=s->etaC*y*(s->wCmax-s->wC[c])/s->wCmax;}}
      if(s->gate)for(int a=0;a<nm;a++){I64 c=m[a];if(!s->xflow[c])continue;I64 p=s->post[c];double y=s->yE[p]-s->thX;if(y<0)y=0;
          if(s->igate && s->iax[c]){I64 k=s->igk[p];double pf=s->pI[k]/(s->pI[k]+s->iKp);s->wX[c]+=s->etaX*y*(s->wXmax-s->wX[c])/s->wXmax*pf;}
          else{double F=1.;if(s->has_modsrc){if(s->has_xmod)F=s->xmod[c]?Mof(s,p):1.;else F=Mof(s,p);}
               s->wX[c]+=(s->has_em?s->etaX*s->etaXm[c]:s->etaX)*y*(s->wXmax-s->wX[c])/s->wXmax*F;}}
      /* 注：Python 中 igate 之律先于通律执行，二者作用于不相交之连接，次序不影响结果 */
      if(s->has_wF && s->gate)for(int a=0;a<nm;a++){I64 c=m[a];if(!s->fmask[c])continue;I64 p=s->post[c];
          double fm=s->has_modsrc?Mof(s,p):1.;
          if(s->fbound){double y=s->yE[p];double dep=(s->V[p]>s->Vlo)&&(y<s->thI);double sp=(y>=s->thI);
            double w=s->wF[c]+s->etaFF*fm*((1.*dep)*(s->wFmax-s->wF[c])/s->wFmax-s->kdF*sp*s->wF[c]/s->wFmax);if(w<0.)w=0.;if(w>s->wFmax)w=s->wFmax;s->wF[c]=w;}
          else{double y=s->yE[p]-s->thX;if(y<0)y=0;double w=s->wF[c]+s->etaFF*y*(s->wFmax-s->wF[c])/s->wFmax*fm;if(w<0.)w=0.;if(w>s->wFmax)w=s->wFmax;s->wF[c]=w;}}
      for(int a=0;a<nm;a++){I64 c=m[a];if(s->inh[c])continue;double se=scale[a];s->Ac[c]+=se;s->nr[c]+=se;s->nd[c]+=se;s->e1[c]+=se;}
      for(int a=0;a<nm;a++){I64 c=m[a];if(!s->inh[c])continue;s->yI[c]+=1.;}
      for(int a=0;a<nm;a++){I64 c=m[a];if(!s->inh[c])continue;I64 p=s->post[c];
          if(s->istdp && s->gate && s->irule==1){double y=s->yE[p];double dep=(s->V[p]>s->Vlo)&&(y<s->thI);double sp=(y>=s->thI);double fm=s->has_modsrc?Mof(s,p):1.;
            double w=s->wI[c]+s->etaF*fm*(dep*(s->wImax-s->wI[c])/s->wImax-s->kdI*sp*s->wI[c]/s->wImax);if(w<0.2)w=0.2;if(w>s->wImax)w=s->wImax;s->wI[c]=w;}
          else if(s->istdp && s->gate && s->irule==2){s->wI[c]+=s->etaF*(s->wImax-s->wI[c])/s->wImax*(s->has_modsrc?Mof(s,p):1.);}}
      {double gGK=s->gG*s->K;for(int a=0;a<nm;a++){I64 c=m[a];if(!s->inh[c])continue;s->Gc[c]+=gGK*scale[a]*s->wI[c];}}
      if(s->nGB){const double c0=0.52*0.5*0.3;for(int a=0;a<nm;a++){I64 c=m[a];if(!s->inh[c]||!s->gbm[c])continue;I64 j=s->gbpos[c];s->Rb[j]+=c0*(rel[a]/s->U)*(1.-s->Rb[j]);}}
      s->qn[r]=0;
    }
    int M=s->M;
    {const int dI=(s->istdp && (s->irule==1||s->irule==2));const double eF=s->has_wF?exp(-dt/s->tauFF):1.,eC=s->chan?exp(-dt/s->tauC):1.;
     for(int c=0;c<M;c++){            /* 合并之逐连接衰减；值已在定点（x=1、wI=1、wX=1、wF=0、wC=0、yI=0）者其更新恒为零，跳过（结果逐位不变） */
       if(s->x[c]!=1.)s->x[c]+=dt*(1-s->x[c])/s->trc[c];
       if(dI && s->wI[c]!=1.)s->wI[c]+=dt*(1.-s->wI[c])/s->tauF;
       if(s->xflow[c] && s->wX[c]!=1.)s->wX[c]+=dt*(1.-s->wX[c])/(s->has_em?s->tauXv[c]:s->tauX);
       if(s->has_wF && s->wF[c]!=0.)s->wF[c]*=eF;
       if(s->chan && s->wC[c]!=0.)s->wC[c]*=eC;
       if(s->yI[c]!=0.)s->yI[c]*=E20;}}
    if(s->pgate){double e=exp(-dt/s->tauG);for(int k=0;k<s->L;k++)s->gtr[k]*=e;}
    if(s->rgate){double e=exp(-dt/s->tauRT);for(int k=0;k<s->nG;k++)s->rT[k]*=e;}
    if(s->igate){double e=exp(-dt/s->tauIG),e2=exp(-dt/s->tauIP2);for(int k=0;k<s->nG;k++){s->gI[k]*=e;s->pI[k]*=e2;}}
    for(int i=0;i<N;i++)s->yE[i]*=E20;
    if(s->nGB){double e=exp(-dt*0.0045);for(int j=0;j<s->nGB;j++){s->Rb[j]*=e;s->Gb[j]+=dt*(0.18*s->Rb[j]-0.034*s->Gb[j]);}}
    if(s->has_modsrc)s->mod*=exp(-dt/s->tauM);
    if(s->has_msheet){double e=exp(-dt/s->tauM);for(int k=0;k<s->nsheet;k++)s->modv[k]*=e;}
    /* 电流：三项皆零之连接贡献恒为零，跳过 */
    double*Isyn=s->Isyn;memset(Isyn,0,sizeof(double)*N);
    {double*Bn=s->sm;for(int i=0;i<N;i++)Bn[i]=1/(1+exp(-.062*s->V[i])/3.57);
     for(int c=0;c<M;c++){double Ac=s->Ac[c],nd=s->nd[c],nr=s->nr[c],Gc=s->Gc[c];if(Ac==0.&&nd==nr&&Gc==0.)continue;
       I64 p=s->post[c];double Vp=s->V[p];double gNc=(nd-nr)*s->nrm;
       Isyn[p]+=s->gA*Ac*s->Wc[c]*Vp+s->gN*gNc*s->Wc[c]*Bn[p]*Vp+Gc*(Vp-s->Egaba);}}
    double Kn=pow(s->Kh,s->nh);
    if(s->nGB){double*tmp=s->sm;memset(tmp,0,sizeof(double)*N);for(int j=0;j<s->nGB;j++){double g4=pow(s->Gb[j],4.);tmp[s->post[s->gbi[j]]]+=s->gbg[j]*g4/(g4+100.);}
      for(int i=0;i<N;i++)Isyn[i]=Isyn[i]+tmp[i]*(s->V[i]-(-95.));}
    for(int i=0;i<N;i++){double V=s->V[i];double can=pow(s->ca[i],s->nh);double h=can/(can+Kn);int act=s->ref[i]<=0;
      double z=(V-s->VT-s->dVT[i])/s->DT;if(z>20.)z=20.;double ex=s->GL*s->DT*exp(z);double Ip=s->intr[i]*(V-s->ENA);
      double dV=(-s->GL*(V-s->EL)+ex-s->w1[i]-s->gSK*h*(V-s->EK)-Isyn[i]+I[i]-Ip)/s->C;
      double Vn=V+dt*dV;if(Vn>s->VPK)Vn=s->VPK;s->V[i]=act?Vn:V;s->ref[i]-=dt;}
    {double eca=exp(-dt/s->tca),eb=exp(-dt/s->tb);
     for(int i=0;i<N;i++){s->w1[i]+=dt*(s->a1*(s->V[i]-s->EL)-s->w1[i])/s->tw1;s->ca[i]*=eca;s->bA[i]*=eb;
       s->u[i]+=dt*(-s->GL*s->u[i]-Isyn[i]+I[i]-s->intr[i]*(s->EL+s->u[i]-s->ENA))/s->C;}}
    {double kaN=s->kca*s->aN,ev=exp(-dt/s->tau_v),eA=exp(-dt/s->tA),eG=exp(-dt/s->tG),er=exp(-dt/s->trN),ed=exp(-dt/s->tdN),ee=exp(-dt/s->teA),dte=dt/s->teA,E1=exp(1.);
     for(int i=0;i<N;i++)s->cVn[i]*=ev;
     for(int c=0;c<M;c++){double nd=s->nd[c],nr=s->nr[c];
       if(nd!=0.||nr!=0.||s->Cc[c]!=0.){I64 p=s->post[c];double gNc=(nd-nr)*s->nrm;double Vs=s->EL+s->u[p]+s->Ae*s->e2[c]+s->Ab*s->bA[p];double Bs=1/(1+exp(-.062*Vs)/3.57);
         s->Cc[c]+=dt*(kaN*gNc*Bs*(130.-Vs)-s->Cc[c]/s->tau_c);}
       if(s->Ac[c]!=0.)s->Ac[c]*=eA;if(s->Gc[c]!=0.)s->Gc[c]*=eG;if(nr!=0.)s->nr[c]=nr*er;if(nd!=0.)s->nd[c]=nd*ed;
       if(s->e1[c]!=0.||s->e2[c]!=0.){s->e2[c]=s->e2[c]*ee+s->e1[c]*dte*E1;s->e1[c]*=ee;}}}
    s->kstep++;
    if(s->nxn && s->kstep%200==0){
      for(int q=0;q<s->nxn;q++){double*sm=s->sm;memset(sm,0,sizeof(double)*N);
        for(I64 a=s->xnptr[q];a<s->xnptr[q+1];a++){I64 c=s->xnidx[a];sm[s->post[c]]+=s->wX[c]*s->gconn[c];}
        double*tot=s->xntot+s->xntotptr[q];
        for(I64 a=s->xnptr[q];a<s->xnptr[q+1];a++){I64 c=s->xnidx[a];I64 p=s->post[c];double f=sm[p]>0? tot[p]/(sm[p]>1e-12?sm[p]:1e-12):1.;s->wX[c]*=f;}}}
    /* 发放 */
    int nf=0;int cmod=0;int csh[8]={0};
    for(int i=0;i<N;i++)if(s->V[i]>=s->VPK){
      s->V[i]=s->Vr;s->w1[i]+=s->b1;s->ca[i]+=1.;s->ref[i]=s->REF;s->bA[i]+=1.;s->yE[i]+=1.;
      s->cVn[i]+=s->kca*s->aV*s->tv*exp(1.);
      if(s->nsp>=s->capsp){s->capsp*=2;s->spt=realloc(s->spt,sizeof(double)*s->capsp);s->spi=realloc(s->spi,sizeof(I64)*s->capsp);}
      s->spt[s->nsp]=t;s->spi[s->nsp]=i;s->nsp++;
      if(s->has_modsrc && s->srcmark[i])cmod++;
      if(s->has_msheet)for(int k=0;k<s->nsheet;k++)if(s->sheetmark[(size_t)k*N+i])csh[k]++;
      if(s->igate && s->igk[i]>=0)s->gI[s->igk[i]]+=1.;
      int no=(int)(s->outptr[i+1]-s->outptr[i]);
      if(nf+no>s->outcap){while(nf+no>s->outcap)s->outcap*=2;s->outbuf=realloc(s->outbuf,sizeof(I64)*s->outcap);}
      memcpy(s->outbuf+nf,s->outidx+s->outptr[i],sizeof(I64)*no);nf+=no;
    }
    if(s->has_modsrc)s->mod+=(double)cmod/s->srclen;   /* 同 Python：本步计数/源数，一次加 */
    if(s->has_msheet)for(int k=0;k<s->nsheet;k++)s->modv[k]+=(double)csh[k]/s->sheetlen[k];
    if(nf){qsort(s->outbuf,nf,sizeof(I64),cmpI);
      for(int a=0;a<nf;a++){I64 c=s->outbuf[a];I64 k=(I64)rint((t+s->dl[c])/dt);qpush(s,k,c);}}
    s->t+=dt;
  }
  _mm_setcsr(csr0);
  return s->nsp;
}
