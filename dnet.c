/* dnet.c —— 网络档之事件驱动写法（2026-12-11，作者 06:44 令"全面换档，直接开写"）。
   与 net_red3.Net.step 同一模型、同一方程：
   · 突触电流核（AMPA Ac、NMDA nr/nd、GABA_A Gc）皆线性衰减，在同一后元上合并为总量 GA、GNr、GNd、GG 再衰减——数学上全同；
   · 连接上之慢量（压抑恢复 x、抑制加深退回 wI、流经加深退回 wX、快层 wF、浅痕 wC）改为惰性：脉冲到达时按"距上次过几步"一次补算（Euler 递推之闭式）；
   · 接触钙（e1/e2/Cc）、棘电位（u、bA）、cVn、yI 只服务于 GB 可塑与 Vogels 规则，二者关闭时不影响膜电位，去之；
   · GABA_B（逐连接、非线性读出）照原式逐连接算。
   仅支持实际所用之设置：chan、pgate(gmaxp)、igate、rgate、xflow/xmod、msheet、逐连接加深倍率、wF(fbound)、irule bound/flow、GABA_B、xnorm。 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <xmmintrin.h>
#include <pmmintrin.h>
typedef int64_t I64;
typedef struct{
  int N,M,L,nGB,nG,nsheet,nxn;
  double dt,t,mod,tauM;I64 kstep,kabs;
  /* 细胞 */
  double *V,*w1,*ca,*ref,*yE,*intr,*dVT;
  double *GA,*GNr,*GNd,*GG;
  /* 连接 */
  I64 *pre,*post;double *x,*Uc,*trc,*gconn,*wX,*wF,*wC,*wI,*dl,*Wc;I64 *lastk;
  uint8_t *inh,*xflow,*xmod,*fmask,*cmask,*pgm,*ebm,*iax;
  int pgate,pmode,cgate,cgrel;I64 *ncolp;double *gtr,g0,gmaxp,tauG,pA,pK,cg0;
  int igate;I64 *igc,*igk;double *gI,*pI,ig0,iKg,tauIG,tauIP2,iKp;
  int rgate;uint8_t *rgm;I64 *rgc;double *rT,rKr,tauRT;
  I64 *gbi,*gbpos;uint8_t *gbm;double *Rb,*Gb,*gbg;
  int has_modsrc,has_msheet,has_xmod;uint8_t *srcmark;double srclen;I64 *msheet;double *modv;uint8_t *sheetmark;double *sheetlen;
  int chan;double etaC,wCmax,tauC;
  int gate;double etaX,thX,wXmax,tauX;int has_em;double *etaXm,*tauXv;int has_im;double *etaIm,*tauIv;
  int has_wF,fbound;double etaFF,wFmax,kdF,tauFF,Vlo,thI;
  int irule;int istdp;double etaF,wImax,kdI,tauF;
  I64 *xnptr,*xnidx;double *xntot;I64 *xntotptr;
  I64 *outptr,*outidx;
  double gA,gN,gG,Egaba,tA,tG,U,K,kca,nrm,trN,tdN;
  double GL,EL,VPK,REF,EK,ENA,C,VT,DT,Vr,a1,tw1,b1,gSK,tca,Kh,nh;
  int R;I64 *qkey;int *qn,*qcap;I64 **qb;
  int nsp,capsp;double *spt;I64 *spi;
  double *scale,*rel,*Isyn,*tmp,*tmp2,*tmp3;I64 *outbuf;int outcap;
  /* 噪声：外给（逐步缓冲）或内生 */
  int noise_c;double mu,sigma;uint64_t rs[4];int Nb;
} Net;
static void qpush(Net*s,I64 key,I64 c){int r=(int)(((key%s->R)+s->R)%s->R);
  if(s->qn[r]==0)s->qkey[r]=key;
  if(s->qn[r]>=s->qcap[r]){s->qcap[r]=s->qcap[r]?2*s->qcap[r]:64;s->qb[r]=realloc(s->qb[r],sizeof(I64)*s->qcap[r]);}
  s->qb[r][s->qn[r]++]=c;}
Net* dn_new(void){return calloc(1,sizeof(Net));}
void dn_qinit(Net*s,int R){s->R=R;s->qkey=calloc(R,sizeof(I64));s->qn=calloc(R,sizeof(int));s->qcap=calloc(R,sizeof(int));s->qb=calloc(R,sizeof(I64*));}
void dn_qpush(Net*s,I64 key,I64 c){qpush(s,key,c);}
int dn_qsize(Net*s,int r){return s->qn[r];}
I64 dn_qkey(Net*s,int r){return s->qkey[r];}
I64* dn_qbuf(Net*s,int r){return s->qb[r];}
void dn_qclear(Net*s,int r){s->qn[r]=0;}
void dn_work(Net*s){s->scale=malloc(sizeof(double)*s->M);s->rel=malloc(sizeof(double)*s->M);s->Isyn=malloc(sizeof(double)*s->N);s->tmp=malloc(sizeof(double)*s->N);s->outcap=1024;s->outbuf=malloc(sizeof(I64)*s->outcap);s->capsp=1<<16;s->spt=malloc(sizeof(double)*s->capsp);s->spi=malloc(sizeof(I64)*s->capsp);}
/* xoshiro256+ 与 Box–Muller（内生噪声） */
static inline uint64_t rotl(const uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t xnext(uint64_t*s){const uint64_t r=s[0]+s[3],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return r;}
static inline double xu(uint64_t*s){return ((xnext(s)>>11)+0.5)*(1.0/9007199254740992.0);}
void dn_seed(Net*s,uint64_t a){uint64_t z=a+0x9E3779B97F4A7C15ULL;for(int i=0;i<4;i++){z+=0x9E3779B97F4A7C15ULL;uint64_t y=z;y=(y^(y>>30))*0xBF58476D1CE4E5B9ULL;y=(y^(y>>27))*0x94D049BB133111EBULL;s->rs[i]=y^(y>>31);}}
static double Mof(Net*s,I64 i){return s->has_msheet? s->modv[s->msheet[i]] : s->mod;}
static int cmpI(const void*a,const void*b){I64 x=*(I64*)a,y=*(I64*)b;return x<y?-1:x>y;}
/* 把连接 c 之惰性量补到第 k 步末（含第 k 步衰减） */
static inline void catchup(Net*s,I64 c,I64 k){
  I64 n=k-s->lastk[c];if(n<=0)return;double dn=(double)n,dt=s->dt;
  if(s->x[c]!=1.)s->x[c]=1.-(1.-s->x[c])*pow(1.-dt/s->trc[c],dn);
  if(s->istdp&&(s->irule==1||s->irule==2)&&s->wI[c]!=1.)s->wI[c]=1.-(1.-s->wI[c])*pow(1.-dt/(s->has_im?s->tauIv[c]:s->tauF),dn);
  if(s->xflow[c]&&s->wX[c]!=1.){double tx=s->has_em?s->tauXv[c]:s->tauX;s->wX[c]=1.-(1.-s->wX[c])*pow(1.-dt/tx,dn);}
  if(s->has_wF&&s->wF[c]!=0.)s->wF[c]*=pow(exp(-dt/s->tauFF),dn);
  if(s->chan&&s->wC[c]!=0.)s->wC[c]*=pow(exp(-dt/s->tauC),dn);
  s->lastk[c]=k;}
void dn_catchall(Net*s){for(I64 c=0;c<s->M;c++)catchup(s,c,s->kabs-1);}
int dn_ftz=1;
/* 跑 nstep 步；Iext：nstep×N 之外入（noise_c=0 时含噪声；=1 时只含 inp，噪声内生） */
int dn_run(Net*s,int nstep,const double*Iext){
  unsigned int csr0=_mm_getcsr();if(dn_ftz)_mm_setcsr(csr0|0x8040);
  int N=s->N;double dt=s->dt;s->nsp=0;
  const double E20=exp(-dt/20.),eA=exp(-dt/s->tA),eG=exp(-dt/s->tG),er=exp(-dt/s->trN),ed=exp(-dt/s->tdN),eca=exp(-dt/s->tca);
  const double Kn=pow(s->Kh,s->nh);
  double*Iin=s->tmp;
  for(int st=0;st<nstep;st++){
    const double*I=Iext+(size_t)st*N;double t=s->t;I64 k=s->kabs;
    I64 key=(I64)rint(t/dt);int r=(int)(((key%s->R)+s->R)%s->R);
    if(s->qn[r]>0 && s->qkey[r]==key){
      int nm=s->qn[r];I64*m=s->qb[r];double*scale=s->scale,*rel=s->rel;
      for(int a=0;a<nm;a++)catchup(s,m[a],k-1);
      for(int a=0;a<nm;a++){I64 c=m[a];double Uc=s->Uc[c];rel[a]=Uc*s->x[c];}
      for(int a=0;a<nm;a++){I64 c=m[a];s->x[c]-=rel[a];}
      for(int a=0;a<nm;a++){I64 c=m[a];scale[a]=rel[a]/s->Uc[c]*s->gconn[c]*(s->wX[c]+s->wF[c]);}
      if(s->chan)for(int a=0;a<nm;a++){I64 c=m[a];if(s->cmask[c])scale[a]=scale[a]*(1.+s->wC[c]);}
      if(s->pgate){
        for(int a=0;a<nm;a++){I64 c=m[a];if(s->pgm[c])s->gtr[s->ncolp[s->post[c]]]+=1.;}
        int any=0;for(int a=0;a<nm;a++)if(s->ebm[m[a]]){any=1;break;}
        if(any&&s->pmode==1){for(int a=0;a<nm;a++){I64 c=m[a];if(s->ebm[c]){double z=s->gtr[s->ncolp[s->post[c]]]/s->pK;if(z>1.)z=1.;scale[a]=scale[a]*(1.+s->pA*pow(z,s->gmaxp));}}}   /* 毛塞绝对式（2026-12-11 17:50）：意向在等——维到之道放大其 e→b，至多 1+pA */
        else if(any){double mx=s->gtr[0];for(int q=1;q<s->L;q++)if(s->gtr[q]>mx)mx=s->gtr[q];
          for(int a=0;a<nm;a++){I64 c=m[a];if(s->ebm[c]){double gr=s->gtr[s->ncolp[s->post[c]]]/(mx+1e-6);double ge=s->g0+(1.-s->g0)*pow(gr,s->gmaxp);scale[a]=scale[a]*ge;}}}
      }
      if(s->igate)for(int a=0;a<nm;a++){I64 c=m[a];I64 q=s->igc[c];if(q>=0){double z=s->gI[q]/s->iKg;if(z>1.)z=1.;double ge=s->ig0+(1.-s->ig0)*(z*z);scale[a]=scale[a]*ge;s->pI[q]+=ge;}}
      if(s->rgate){for(int a=0;a<nm;a++){I64 c=m[a];if(s->rgm[c])s->rT[s->igk[s->post[c]]]+=s->wX[c];}
        for(int a=0;a<nm;a++){I64 c=m[a];I64 q=s->rgc[c];if(q>=0){double z=s->rT[q]/s->rKr;scale[a]=scale[a]*(z*z/(1.+z*z));}}}
      if(s->chan)for(int a=0;a<nm;a++){I64 c=m[a];if(s->cmask[c]){double y=s->yE[s->post[c]]-s->thX;if(y<0)y=0;if(s->cgate){double z;if(s->cgrel){double mx=1e-6;for(int q=0;q<s->L;q++)if(s->gtr[q]>mx)mx=s->gtr[q];z=s->gtr[s->ncolp[s->post[c]]]/mx;}else{z=s->gtr[s->ncolp[s->post[c]]]/s->pK;}if(z>1.)z=1.;y*=s->cg0+(1.-s->cg0)*pow(z,s->gmaxp);}s->wC[c]+=s->etaC*y*(s->wCmax-s->wC[c])/s->wCmax;}}
      if(s->gate)for(int a=0;a<nm;a++){I64 c=m[a];if(!s->xflow[c])continue;I64 p=s->post[c];double y=s->yE[p]-s->thX;if(y<0)y=0;
          if(s->igate && s->iax[c]){I64 q=s->igk[p];if(q<0)q=s->igc[c];double pf=s->pI[q]/(s->pI[q]+s->iKp);s->wX[c]+=s->etaX*y*(s->wXmax-s->wX[c])/s->wXmax*pf;}
          else{double F=1.;if(s->has_modsrc){if(s->has_xmod)F=s->xmod[c]?Mof(s,p):1.;else F=Mof(s,p);}
               s->wX[c]+=(s->has_em?s->etaX*s->etaXm[c]:s->etaX)*y*(s->wXmax-s->wX[c])/s->wXmax*F;}}
      if(s->has_wF && s->gate)for(int a=0;a<nm;a++){I64 c=m[a];if(!s->fmask[c])continue;I64 p=s->post[c];
          double fm=s->has_modsrc?Mof(s,p):1.;
          if(s->fbound){double y=s->yE[p];double dep=(s->V[p]>s->Vlo)&&(y<s->thI);double sp=(y>=s->thI);
            double w=s->wF[c]+s->etaFF*fm*((1.*dep)*(s->wFmax-s->wF[c])/s->wFmax-s->kdF*sp*s->wF[c]/s->wFmax);if(w<0.)w=0.;if(w>s->wFmax)w=s->wFmax;s->wF[c]=w;}
          else{double y=s->yE[p]-s->thX;if(y<0)y=0;double w=s->wF[c]+s->etaFF*y*(s->wFmax-s->wF[c])/s->wFmax*fm;if(w<0.)w=0.;if(w>s->wFmax)w=s->wFmax;s->wF[c]=w;}}
      for(int a=0;a<nm;a++){I64 c=m[a];if(s->inh[c])continue;double se=scale[a]*s->Wc[c];I64 p=s->post[c];s->GA[p]+=se;s->GNr[p]+=se;s->GNd[p]+=se;}
      for(int a=0;a<nm;a++){I64 c=m[a];if(!s->inh[c])continue;I64 p=s->post[c];
          if(s->istdp && s->gate && s->irule==1){double y=s->yE[p];double dep=(s->V[p]>s->Vlo)&&(y<s->thI);double sp=(y>=s->thI);double fm=s->has_modsrc?Mof(s,p):1.;
            double w=s->wI[c]+(s->has_im?s->etaF*s->etaIm[c]:s->etaF)*fm*(dep*(s->wImax-s->wI[c])/s->wImax-s->kdI*sp*s->wI[c]/s->wImax);if(w<0.2)w=0.2;if(w>s->wImax)w=s->wImax;s->wI[c]=w;}
          else if(s->istdp && s->gate && s->irule==2){s->wI[c]+=s->etaF*(s->wImax-s->wI[c])/s->wImax*(s->has_modsrc?Mof(s,p):1.);}}
      {double gGK=s->gG*s->K;for(int a=0;a<nm;a++){I64 c=m[a];if(!s->inh[c])continue;s->GG[s->post[c]]+=gGK*scale[a]*s->wI[c];}}
      if(s->nGB){const double c0=0.52*0.5*0.3;for(int a=0;a<nm;a++){I64 c=m[a];if(!s->inh[c]||!s->gbm[c])continue;I64 j=s->gbpos[c];s->Rb[j]+=c0*(rel[a]/s->U)*(1.-s->Rb[j]);}}
      /* 本步之衰减：到达之连接补其第 k 步 */
      for(int a=0;a<nm;a++)catchup(s,m[a],k);
      s->qn[r]=0;
    }
    if(s->pgate){double e=exp(-dt/s->tauG);for(int q=0;q<s->L;q++)s->gtr[q]*=e;}
    if(s->rgate){double e=exp(-dt/s->tauRT);for(int q=0;q<s->nG;q++)s->rT[q]*=e;}
    if(s->igate){double e=exp(-dt/s->tauIG),e2=exp(-dt/s->tauIP2);for(int q=0;q<s->nG;q++){s->gI[q]*=e;s->pI[q]*=e2;}}
    for(int i=0;i<N;i++)s->yE[i]*=E20;
    if(s->nGB){double e=exp(-dt*0.0045);for(int j=0;j<s->nGB;j++){s->Rb[j]*=e;s->Gb[j]+=dt*(0.18*s->Rb[j]-0.034*s->Gb[j]);}}
    if(s->has_modsrc)s->mod*=exp(-dt/s->tauM);
    if(s->has_msheet){double e=exp(-dt/s->tauM);for(int q=0;q<s->nsheet;q++)s->modv[q]*=e;}
    /* 外入：内生噪声时就地加 */
    if(s->noise_c){for(int i=0;i<N;i+=2){double u1=xu(s->rs),u2=xu(s->rs),rr=sqrt(-2.*log(u1)),th=6.283185307179586*u2;Iin[i]=s->mu+s->sigma*rr*cos(th)+I[i];if(i+1<N)Iin[i+1]=s->mu+s->sigma*rr*sin(th)+I[i+1];}}
    const double*Ix=s->noise_c?Iin:I;
    double*Isyn=s->Isyn;
    {static double*Bn=0,*EX=0,*CA=0;static int nb=0;if(nb<N){Bn=realloc(Bn,sizeof(double)*N);EX=realloc(EX,sizeof(double)*N);CA=realloc(CA,sizeof(double)*N);nb=N;}
     const double*Vv=s->V;
     #pragma omp simd
     for(int i=0;i<N;i++){Bn[i]=1/(1+exp(-.062*Vv[i])/3.57);double z=(Vv[i]-s->VT-s->dVT[i])/s->DT;z=z>20.?20.:z;EX[i]=exp(z);CA[i]=s->ca[i]>0.?exp(s->nh*log(s->ca[i])):0.;}
     for(int i=0;i<N;i++){double V=Vv[i];Isyn[i]=s->gA*s->GA[i]*V+s->gN*(s->GNd[i]-s->GNr[i])*s->nrm*Bn[i]*V+s->GG[i]*(V-s->Egaba);}
     s->tmp2=EX;s->tmp3=CA;}
    if(s->nGB){double*g=s->Rb==0?0:NULL;(void)g;}
    if(s->nGB){static double*tmpb=0;static int ntb=0;if(ntb<N){tmpb=realloc(tmpb,sizeof(double)*N);ntb=N;}memset(tmpb,0,sizeof(double)*N);
      for(int j=0;j<s->nGB;j++){double G=s->Gb[j];if(G==0.)continue;double G2=G*G,g4=G2*G2;tmpb[s->post[s->gbi[j]]]+=s->gbg[j]*g4/(g4+100.);}
      for(int i=0;i<N;i++)if(tmpb[i]!=0.)Isyn[i]=Isyn[i]+tmpb[i]*(s->V[i]-(-95.));}
    for(int i=0;i<N;i++){double V=s->V[i];double can=s->tmp3[i];double h=can/(can+Kn);int act=s->ref[i]<=0;
      double ex=s->GL*s->DT*s->tmp2[i];double Ip=s->intr[i]*(V-s->ENA);
      double dV=(-s->GL*(V-s->EL)+ex-s->w1[i]-s->gSK*h*(V-s->EK)-Isyn[i]+Ix[i]-Ip)/s->C;
      double Vn=V+dt*dV;if(Vn>s->VPK)Vn=s->VPK;s->V[i]=act?Vn:V;s->ref[i]-=dt;
      s->w1[i]+=dt*(s->a1*(s->V[i]-s->EL)-s->w1[i])/s->tw1;s->ca[i]*=eca;
      s->GA[i]*=eA;s->GG[i]*=eG;s->GNr[i]*=er;s->GNd[i]*=ed;}
    s->kstep++;
    if(s->nxn && s->kstep%200==0){
      for(int q=0;q<s->nxn;q++){double*sm=s->Isyn;memset(sm,0,sizeof(double)*N);
        for(I64 a=s->xnptr[q];a<s->xnptr[q+1];a++){I64 c=s->xnidx[a];catchup(s,c,k);sm[s->post[c]]+=s->wX[c]*s->gconn[c];}
        double*tot=s->xntot+s->xntotptr[q];
        for(I64 a=s->xnptr[q];a<s->xnptr[q+1];a++){I64 c=s->xnidx[a];I64 p=s->post[c];double f=sm[p]>0? tot[p]/(sm[p]>1e-12?sm[p]:1e-12):1.;s->wX[c]*=f;}}}
    int nf=0;int cmod=0;int csh[8]={0};
    for(int i=0;i<N;i++)if(s->V[i]>=s->VPK){
      s->V[i]=s->Vr;s->w1[i]+=s->b1;s->ca[i]+=1.;s->ref[i]=s->REF;s->yE[i]+=1.;
      if(s->nsp>=s->capsp){s->capsp*=2;s->spt=realloc(s->spt,sizeof(double)*s->capsp);s->spi=realloc(s->spi,sizeof(I64)*s->capsp);}
      s->spt[s->nsp]=t;s->spi[s->nsp]=i;s->nsp++;
      if(s->has_modsrc && s->srcmark[i])cmod++;
      if(s->has_msheet)for(int q=0;q<s->nsheet;q++)if(s->sheetmark[(size_t)q*N+i])csh[q]++;
      if(s->igate && s->igk[i]>=0)s->gI[s->igk[i]]+=1.;
      int no=(int)(s->outptr[i+1]-s->outptr[i]);
      if(nf+no>s->outcap){while(nf+no>s->outcap)s->outcap*=2;s->outbuf=realloc(s->outbuf,sizeof(I64)*s->outcap);}
      memcpy(s->outbuf+nf,s->outidx+s->outptr[i],sizeof(I64)*no);nf+=no;
    }
    if(s->has_modsrc)s->mod+=(double)cmod/s->srclen;
    if(s->has_msheet)for(int q=0;q<s->nsheet;q++)s->modv[q]+=(double)csh[q]/s->sheetlen[q];
    if(nf){qsort(s->outbuf,nf,sizeof(I64),cmpI);
      for(int a=0;a<nf;a++){I64 c=s->outbuf[a];I64 kk=(I64)rint((t+s->dl[c])/dt);qpush(s,kk,c);}}
    s->t+=dt;s->kabs++;
  }
  _mm_setcsr(csr0);
  return s->nsp;
}
