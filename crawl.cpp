#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <chrono>
using namespace std; typedef vector<float> VF;
template<class T> vector<T> rd(const char*f){FILE*p=fopen(f,"rb");fseek(p,0,SEEK_END);long n=ftell(p);rewind(p);vector<T>v(n/sizeof(T));size_t k=fread(v.data(),1,n,p);(void)k;fclose(p);return v;}
static uint64_t s;static double U(){s^=s<<13;s^=s>>7;s^=s<<17;return (s>>11)*(1.0/9007199254740992.0);}
const int P=100,T=10;
// returns share of archive solutions that select each link ; v is D x 3 scaled
vector<double> moead(const vector<array<double,3>>&v,int var,int G,int&nep,double&selsh){int D=v.size();vector<array<double,3>>L(P),F(P);vector<vector<int>>B(P);vector<vector<char>>X(P,vector<char>(D));double z[3]={0,0,0};
 auto ev=[&](const vector<char>&x,array<double,3>&f){int n=0;f={0,0,0};for(int i=0;i<D;i++)if(x[i]){n++;for(int j=0;j<3;j++)f[j]+=v[i][j];}if(n)for(auto&q:f)q/=n;};
 for(auto&l:L){double q=0;for(auto&w:l){w=U();q+=w;}for(auto&w:l)w/=q;}
 for(int i=0;i<P;i++){vector<pair<double,int>>d;for(int k=0;k<P;k++){double q=0;for(int j=0;j<3;j++)q+=pow(L[i][j]-L[k][j],2);d.push_back({q,k});}sort(d.begin(),d.end());for(int t=0;t<T;t++)B[i].push_back(d[t].second);}
 for(int i=0;i<P;i++){for(auto&b:X[i])b=U()<.5;ev(X[i],F[i]);for(int j=0;j<3;j++)z[j]=max(z[j],F[i][j]);}
 vector<pair<array<double,3>,vector<char>>>EP;auto add=[&](const array<double,3>&f,const vector<char>&x){for(auto&e:EP)if(e.first[0]>=f[0]&&e.first[1]>=f[1]&&e.first[2]>=f[2])return;EP.erase(remove_if(EP.begin(),EP.end(),[&](auto&e){return f[0]>=e.first[0]&&f[1]>=e.first[1]&&f[2]>=e.first[2];}),EP.end());if(EP.size()<200)EP.push_back({f,x});else EP[(int)(U()*200)]={f,x};};
 vector<char>Y(D);for(int t=0;t<G;t++){double e=(G-t)/(double)G*.45+.05;for(int i=0;i<P;i++){int p=B[i][(int)(U()*T)],q=B[i][(int)(U()*T)];int a=U()*D,b=U()*D;if(a>b)swap(a,b);for(int d=0;d<D;d++)Y[d]=(d>=a&&d<=b)?X[p][d]:X[q][d];
  if(var==0){for(int d=0;d<D;d++)Y[d]=((Y[d]?0.7310586:0.5)+(2*U()-1)*e)>=.5;}else if(var==1&&e>.1224593){for(int d=0;d<D;d++)Y[d]=((Y[d]?0.6224593:0.3775407)+(2*U()-1)*e)>=.5;}
  array<double,3>f;ev(Y,f);for(int j=0;j<3;j++)z[j]=max(z[j],f[j]);for(int n:B[i]){double g1=0,g2=0;for(int j=0;j<3;j++){g1=max(g1,L[n][j]*fabs(f[j]-z[j]));g2=max(g2,L[n][j]*fabs(F[n][j]-z[j]));}if(g1<=g2){X[n]=Y;F[n]=f;}}add(f,Y);}}
 vector<double>r(D,0);double q=0;for(auto&e:X)for(int d=0;d<D;d++){r[d]+=e[d];q+=e[d];}for(auto&x:r)x/=P;nep=EP.size();selsh=q/P/D;return r;}
int main(int c,char**a){ // policy seedfile-run budget G out
 int pol=atoi(a[1]),run=atoi(a[2]),BUD=atoi(a[3]),G=atoi(a[4]);auto ptr=rd<int64_t>("data/ptr.bin");auto dst=rd<int32_t>("data/dst.bin");VF an=rd<float>("data/an.bin"),R=rd<float>("data/R.bin");auto J=rd<uint8_t>("data/J.bin");int N=R.size();
 s=88172645463325252ULL^((uint64_t)(run+1)*0x9E3779B97F4A7C15ULL);for(int i=0;i<50;i++)U();
 vector<int>rel;for(int i=0;i<N;i++)if(J[i]&&ptr[i+1]-ptr[i]>=20)rel.push_back(i);vector<int>seeds;for(int i=0;i<5;i++)seeds.push_back(rel[(int)(U()*rel.size())]);
 for(int i=0;i<pol;i++)U();
 vector<char>st(N,0);vector<float>f1(N,0),f2(N,0);vector<int>cn(N,0),fr,ord;vector<float>pr(N,1.f);vector<int>touched;
 double w0[3]={1/3.,1/3.,1/3.};if(getenv("W3"))sscanf(getenv("W3"),"%lf,%lf,%lf",w0,w0+1,w0+2);int mk=getenv("MASK")?atoi(getenv("MASK")):7;string tag=getenv("TAG")?getenv("TAG"):a[1];
 int hits=0;double sR=0;vector<int>batch=seeds;for(int x:seeds)st[x]=1;double topt=0;long ns=0;double nepm=0,selm=0;int rounds=0;
 FILE*o=fopen((string("crawl/")+tag+"_"+a[2]+".txt").c_str(),"w");
 while((int)ord.size()<BUD&&!batch.empty()){
  for(int u:batch){if((int)ord.size()>=BUD)break;st[u]=2;ord.push_back(u);hits+=J[u];sR+=R[u];if(ord.size()%250==0)fprintf(o,"C %zu %d %.5f %zu\n",ord.size(),hits,sR/ord.size(),fr.size());
   for(int64_t e=ptr[u];e<ptr[u+1];e++){int v=dst[e];f1[v]+=R[u];cn[v]++;f2[v]=max(f2[v],an[e]);if(!st[v]){st[v]=1;fr.push_back(v);touched.push_back(v);}}}
  fr.erase(remove_if(fr.begin(),fr.end(),[&](int v){return st[v]==2;}),fr.end());batch.clear();if(fr.empty())break;
  if(pol==3||pol>=4){ // pagerank on the seen graph
   static vector<float>nx;nx.resize(N);for(int it=0;it<8;it++){for(int v:fr)nx[v]=.15f;for(int v:ord)nx[v]=.15f;for(int u:ord){int64_t m=ptr[u+1]-ptr[u];if(m){float w=.85f*pr[u]/m;for(int64_t e=ptr[u];e<ptr[u+1];e++)nx[dst[e]]+=w;}}for(int v:fr)pr[v]=nx[v];for(int v:ord)pr[v]=nx[v];}}
  int b=100;auto t0=chrono::steady_clock::now();
  if(pol==0){for(int i=0;i<b&&i<(int)fr.size();i++)batch.push_back(fr[i]);}
  else if(pol==1){for(int i=0;i<b&&i<(int)fr.size();i++){int k=i+U()*(fr.size()-i);swap(fr[i],fr[k]);batch.push_back(fr[i]);}}
  else{int M=fr.size();vector<double>S(M);double mx[3]={1e-9,1e-9,1e-9};vector<array<double,3>>f(M);for(int i=0;i<M;i++){int v=fr[i];f[i]={f1[v]/cn[v],f2[v],log1p(pr[v])};for(int j=0;j<3;j++)mx[j]=max(mx[j],f[i][j]);}for(auto&q:f)for(int j=0;j<3;j++)q[j]/=mx[j];
   vector<int>ix(M);for(int i=0;i<M;i++)ix[i]=i;auto top=[&](int k,auto key){k=min(k,M);partial_sort(ix.begin(),ix.begin()+k,ix.end(),[&](int x,int y){double p=key(x),q=key(y);return p!=q?p>q:fr[x]<fr[y];});return vector<int>(ix.begin(),ix.begin()+k);};
   if(pol==2){for(int i:top(b,[&](int i){return f[i][0];}))batch.push_back(fr[i]);}
   else if(pol==3){for(int i:top(b,[&](int i){return f[i][2];}))batch.push_back(fr[i]);}
   else if(pol==4){for(int i:top(b,[&](int i){return w0[0]*f[i][0]+w0[1]*f[i][1]+w0[2]*f[i][2];}))batch.push_back(fr[i]);}
   else{vector<char>in(M,0);vector<int>pool;for(int j=0;j<3;j++)if(mk>>j&1)for(int i:top(400/__builtin_popcount(mk)+1,[&](int i){return f[i][j];}))if(!in[i]){in[i]=1;pool.push_back(i);}
    vector<array<double,3>>v;double lo[3]={9,9,9},hi[3]={-9,-9,-9};for(int i:pool){v.push_back(f[i]);for(int j=0;j<3;j++){lo[j]=min(lo[j],f[i][j]);hi[j]=max(hi[j],f[i][j]);}}for(auto&q:v)for(int j=0;j<3;j++)q[j]=!(mk>>j&1)?0:hi[j]>lo[j]?(q[j]-lo[j])/(hi[j]-lo[j]):.5;
    int ne;double ss;auto r=moead(v,pol-5,G,ne,ss);nepm+=ne;selm+=ss;vector<int>k(pool.size());for(size_t i=0;i<k.size();i++)k[i]=i;for(size_t i=0;i<k.size();i++)swap(k[i],k[i+(size_t)(U()*(k.size()-i))]);stable_sort(k.begin(),k.end(),[&](int x,int y){return r[x]>r[y];});for(int i=0;i<b&&i<(int)k.size();i++)batch.push_back(fr[pool[k[i]]]);}}
  topt+=chrono::duration<double>(chrono::steady_clock::now()-t0).count();rounds++;}
 fprintf(o,"T %.3f %d %.2f %.4f\nO",topt,rounds,nepm/max(rounds,1),selm/max(rounds,1));for(int u:ord)fprintf(o," %d",u);fprintf(o,"\n");fclose(o);printf("%d %d hits %d of %zu t %.1f nep %.1f sel %.3f\n",pol,run,hits,ord.size(),topt,nepm/max(rounds,1),selm/max(rounds,1));}
