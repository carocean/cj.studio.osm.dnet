/* 12-16 c37 vmath：神经元超越函数之向量化（libmvec，≤4 ulp），方程同、舍入异；缺省启用（n.vmath 默认为 1）。 */
#include <math.h>
void dn_vm(int N,const double*restrict V,const double*restrict dVT,const double*restrict ca,double VT,double DT,double nh,double*restrict Bn,double*restrict EX,double*restrict CA){
 #pragma omp simd
 for(int i=0;i<N;i++){Bn[i]=1/(1+exp(-.062*V[i])/3.57);double z=(V[i]-VT-dVT[i])/DT;z=z>20.?20.:z;EX[i]=exp(z);double c=ca[i];double lc=log(c>0.?c:1.);CA[i]=c>0.?exp(nh*lc):0.;}
}
