// gcc -Ofast -march=native ; detector g(x)=sum w_j*s(k*(z_j-c_j)); theta=(w in[-1,1]^d, c in[0,1]^d, delta in[-1,1])
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#define MAXD 40
#define NA 30
static uint64_t s; static double U(){s^=s<<13;s^=s>>7;s^=s<<17;return (s>>11)*(1.0/9007199254740992.0);}
static double G(){return sqrt(-2*log(U()+1e-300))*cos(6.283185307179586*U());}
static float *Z;static int *Y;static int n,d,DIM;static float *acc;static long nev;static double pr[4]={1.2,0.6,0.5,0.05};void setp(double a,double b,double c,double e){pr[0]=a;pr[1]=b;pr[2]=c;pr[3]=e;}
#define KAP 8.0f
static void score(const float*z,int m,const double*t,float*o){memset(o,0,m*sizeof(float));float sw=1e-6f;for(int j=0;j<d;j++)sw+=fabsf((float)t[j]);
 for(int j=0;j<d;j++){float w=(float)t[j]/sw,c=(float)t[d+j];const float*zz=z+(size_t)j*m;for(int i=0;i<m;i++){float u=KAP*(zz[i]-c);o[i]+=w*u/(1.0f+fabsf(u));}}}
static double fit4(const float*o,const int*y,int m,double del,double*q){long tp=0,fp=0,fn=0,tn=0;float dl=del;for(int i=0;i<m;i++){int h=o[i]>=dl;tp+=h&y[i];fp+=h&!y[i];fn+=(!h)&y[i];}tn=m-tp-fp-fn;double a=(double)(tp+tn)/m,p=tp+fp?(double)tp/(tp+fp):0,r=tp+fn?(double)tp/(tp+fn):0,f=p+r?2*p*r/(p+r):0;if(q){q[0]=a;q[1]=p;q[2]=r;q[3]=f;}return (a+p+r+f)/4;}
static double F(const double*t){nev++;score(Z,n,t,acc);return fit4(acc,Y,n,t[2*d],0);}
static double lo[2*MAXD+1],hi[2*MAXD+1];static void cl(double*x){for(int j=0;j<DIM;j++){if(x[j]<lo[j])x[j]=lo[j];if(x[j]>hi[j])x[j]=hi[j];}}
static double X[NA][2*MAXD+1],V[NA][2*MAXD+1],P[NA][2*MAXD+1],PH[NA][2*MAXD+1],Q[NA][2*MAXD+1],FP[NA],FX[NA],B[2*MAXD+1],FB;static double W[MAXD];
static double divs(){double m[2*MAXD+1]={0},r=0;for(int i=0;i<NA;i++)for(int j=0;j<DIM;j++)m[j]+=X[i][j]/NA;for(int i=0;i<NA;i++){double q=0;for(int j=0;j<DIM;j++)q+=pow((X[i][j]-m[j])/(hi[j]-lo[j]),2);r+=sqrt(q);}return r/NA;}
static void base(double*e){ // class separation of each feature: |AUC-0.5| via mean difference of rank-like z
 for(int j=0;j<d;j++){double a=0,b=0;long na=0,nb=0;for(int i=0;i<n;i++){float z=Z[(size_t)j*n+i];if(Y[i]){a+=z;na++;}else{b+=z;nb++;}}e[j]=fabs(a/na-b/nb);}}
static void setW(const double*e,const double*t){double q=0;for(int j=0;j<d;j++){W[j]=0.2+e[j]*(t?1+2*fabs(t[j]):1);q+=W[j];}for(int j=0;j<d;j++)W[j]*=d/q;}
static void rec(int i,const double*x,double f){if(f>=FP[i]){FP[i]=f;memcpy(P[i],x,sizeof P[i]);if(f>=FB){FB=f;memcpy(B,x,sizeof B);}}}
// sel: 0 SO 1 QSO 2 WSO 3 IWQSO 4 PSO 5 QPSO 6 DE 7 GWO 8 RS
static void run(int alg,int T,double*cv,double*dv){double e[MAXD];base(e);setW(e,0);FB=-1;for(int j=0;j<DIM;j++){}
 for(int i=0;i<NA;i++){FP[i]=-1;for(int j=0;j<DIM;j++){X[i][j]=lo[j]+U()*(hi[j]-lo[j]);V[i][j]=0;PH[i][j]=M_PI/4;}FX[i]=F(X[i]);rec(i,X[i],FX[i]);}
 for(int t=0;t<T;t++){double tt=(double)t/T;
  if(alg<4){int qu=alg&1,wt=alg&2;double al=0.7*(1-tt)+0.2,be=pr[0];
   if(wt&&t%10==0&&t)setW(e,B);
   double mb[2*MAXD+1]={0};if(qu)for(int i=0;i<NA;i++)for(int j=0;j<DIM;j++)mb[j]+=P[i][j]/NA;
   for(int i=0;i<NA;i++){double x[2*MAXD+1];double rot=pr[3]*M_PI*(FB-FP[i])/(fabs(FB)+1e-12)+0.01*M_PI;
    for(int j=0;j<DIM;j++){double w=(wt&&j<2*d)?W[j%d]:1;double x0=X[i][j];
     if(qu&&U()<pr[2]*(1-tt)+0.1){PH[i][j]+=rot;if(PH[i][j]>0.45*M_PI)PH[i][j]=0.45*M_PI;double sn=sin(PH[i][j]);double at=U()<sn*sn?B[j]:P[i][j];double L=pr[1]*(1-0.8*tt)*fabs(mb[j]-X[i][j]);x0=at+(U()<.5?-1:1)*L*log(1/(U()+1e-300));}
     double D=U()*(P[i][j]-x0)+U()*(B[j]-x0);double st=al*V[i][j]+be*w*D;double vm=0.25*(hi[j]-lo[j]);if(st>vm)st=vm;if(st<-vm)st=-vm;x[j]=x0+st;V[i][j]=st;}
    cl(x);double f=F(x);memcpy(X[i],x,sizeof x);FX[i]=f;rec(i,x,f);}
  }else if(alg==4){for(int i=0;i<NA;i++){double w=0.9-0.5*tt;for(int j=0;j<DIM;j++){double vm=0.25*(hi[j]-lo[j]);V[i][j]=w*V[i][j]+2*U()*(P[i][j]-X[i][j])+2*U()*(B[j]-X[i][j]);if(V[i][j]>vm)V[i][j]=vm;if(V[i][j]<-vm)V[i][j]=-vm;X[i][j]+=V[i][j];}cl(X[i]);double f=F(X[i]);rec(i,X[i],f);}
  }else if(alg==5){double mb[2*MAXD+1]={0},a=1.0-0.5*tt;for(int i=0;i<NA;i++)for(int j=0;j<DIM;j++)mb[j]+=P[i][j]/NA;for(int i=0;i<NA;i++){for(int j=0;j<DIM;j++){double u=U(),p=u*P[i][j]+(1-u)*B[j];X[i][j]=p+(U()<.5?-1:1)*a*fabs(mb[j]-X[i][j])*log(1/(U()+1e-300));}cl(X[i]);double f=F(X[i]);rec(i,X[i],f);}
  }else if(alg==6){for(int i=0;i<NA;i++){int a,b,c;do a=U()*NA;while(a==i);do b=U()*NA;while(b==i||b==a);do c=U()*NA;while(c==i||c==a||c==b);double x[2*MAXD+1];int jr=U()*DIM;for(int j=0;j<DIM;j++)x[j]=(U()<0.9||j==jr)?P[a][j]+0.5*(P[b][j]-P[c][j]):P[i][j];cl(x);double f=F(x);rec(i,x,f);memcpy(X[i],P[i],sizeof x);}
  }else if(alg==7){double a=2*(1-tt);int o[3]={0,0,0};double bv=-1;for(int r=0;r<3;r++){bv=-1;for(int i=0;i<NA;i++){int u=0;for(int q=0;q<r;q++)if(o[q]==i)u=1;if(!u&&FP[i]>bv){bv=FP[i];o[r]=i;}}}double L[3][2*MAXD+1];for(int r=0;r<3;r++)memcpy(L[r],P[o[r]],sizeof L[r]);
   for(int i=0;i<NA;i++){double x[2*MAXD+1];for(int j=0;j<DIM;j++){double q=0;for(int r=0;r<3;r++){double A=2*a*U()-a,C=2*U();q+=L[r][j]-A*fabs(C*L[r][j]-X[i][j]);}x[j]=q/3;}cl(x);memcpy(X[i],x,sizeof x);double f=F(x);rec(i,x,f);}
  }else for(int i=0;i<NA;i++){for(int j=0;j<DIM;j++)X[i][j]=lo[j]+U()*(hi[j]-lo[j]);double f=F(X[i]);rec(i,X[i],f);}
  cv[t]=FB;dv[t]=divs();}}
int train(int alg,int T,uint64_t seed,float*z,int*y,int n_,int d_,double*best,double*cv,double*dv,double*wout,double*sec){Z=z;Y=y;n=n_;d=d_;DIM=2*d+1;acc=malloc(n*sizeof(float));s=88172645463325252ULL^((seed+1)*0x9E3779B97F4A7C15ULL);for(int i=0;i<50;i++)U();for(int j=0;j<d;j++){lo[j]=-1;hi[j]=1;lo[d+j]=0;hi[d+j]=1;}lo[2*d]=-1;hi[2*d]=1;nev=0;struct timespec a,b;clock_gettime(CLOCK_MONOTONIC,&a);run(alg,T,cv,dv);clock_gettime(CLOCK_MONOTONIC,&b);*sec=(b.tv_sec-a.tv_sec)+1e-9*(b.tv_nsec-a.tv_nsec);memcpy(best,B,DIM*sizeof(double));memcpy(wout,W,d*sizeof(double));free(acc);return nev;}
void predict(float*z,int m,int d_,double*t,float*o){d=d_;score(z,m,t,o);}
