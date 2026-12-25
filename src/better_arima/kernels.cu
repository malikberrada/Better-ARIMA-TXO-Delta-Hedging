// Shared double precision implementation. Compile as C++17 or as CUDA C++ with NVRTC.
#ifdef __CUDACC_RTC__
#define DEV __device__ __forceinline__
#else
#include <cmath>
using namespace std;
#define DEV inline
#endif
DEV double sq(double x){return x*x;}
DEV double clip(double x,double l,double u){return fmin(u,fmax(x,l));}
DEV double cdf(double x){return .5*erfc(-.7071067811865475244*x);}
DEV double nd(double x){return .398942280401432678*exp(-.5*x*x);}
DEV double black(double f,double k,double s,double d,double cp){
    if(s<1e-10) return d*fmax(cp*(f-k),0.);
    double a=log(f/k)/s+.5*s;
    return d*cp*(f*cdf(cp*a)-k*cdf(cp*(a-s)));
}
// x = [F,K,T,cp,r,premium_or_vol]. gamma, vega, theta, rho at frozen Black IV.
DEV void blackrow(const double*x,double*y,bool inverse) {
    double f=x[0],k=x[1],t=x[2],cp=x[3],r=x[4],p=x[5],d=exp(-r*t),rt=sqrt(t);
    double v=p;
    if(inverse){
        double lo=0,hi=6;
        if(p<=d*fmax(0.,cp*(f-k)) || p>=black(f,k,hi*rt,d,cp)){
            for(int i=0;i<7;++i)y[i]=-1;
            return;
        }
        for(int j=0;j<38;++j){
            v=.5*(lo+hi);
            if(black(f,k,v*rt,d,cp)>p)hi=v;else lo=v;
        }
        v=.5*(lo+hi);
    }
    double s=v*rt,a=log(f/k)/s+.5*s;
    y[0]=v;y[1]=black(f,k,s,d,cp);
    y[2]=d*cp*cdf(cp*a);y[3]=d*nd(a)/(f*s);
    y[4]=d*f*nd(a)*rt;y[5]=r*y[1]-y[4]*v/(2*t);y[6]=-t*y[1];
}
// Three forward variance buckets, followed by rho and eta.
DEV double theta(const double*p,double t) {
    return p[0]*fmin(t,21./365)+p[1]*clip(t-21./365,0.,29./365)+p[2]*fmax(0.,t-50./365);
}
DEV double wssvi(const double*p,double t,double k,double*wk){
    double a=theta(p,t),u=p[4]*k/sqrt(a*(1+a)),r=p[3],b=sqrt(1+u*(u+2*r));
    if(wk) *wk=.5*p[4]*sqrt(a/(1+a))*(r+(u+r)/b);
    return .5*a*(1+r*u+b);
}
DEV double sprice(const double*p,double f,double k,double t,double d,double cp) {
    return black(f,k,sqrt(wssvi(p,t,log(k/f),nullptr)),d,cp);
}
DEV void surface(const double*x,double*y) {
    double f=x[0],k=x[1],t=x[2],cp=x[3],r=x[4],d=exp(-r*t),a;
    const double*p=x+5;
    double w=wssvi(p,t,log(k/f),&a),s=sqrt(w),z=log(f/k)/s+.5*s;
    y[0]=black(f,k,s,d,cp);
    y[1]=d*(cp*cdf(cp*z)-nd(z)*a/(2*s)); // total derivative under sticky log-moneyness
    double b=f*1e-4;
    y[2]=(sprice(p,f+b,k,t,d,cp)-2*y[0]+sprice(p,f-b,k,t,d,cp))/sq(b);
    y[3]=s/sqrt(t); y[4]=d*f*nd(z)*sqrt(t);
    b=fmin(1.e-5,t*.1);
    y[5]=(sprice(p,f,k,t-b,exp(-r*(t-b)),cp)-sprice(p,f,k,t+b,exp(-r*(t+b)),cp))/(2*b);
    y[6]=-t*y[0];
}
// Scenarios are available at t. No observed next-day value is an input.
DEV void project(const double*x,const double*tab,int m,double*y){
    double f=x[0],k=x[1],t=x[2],cp=x[3],d=exp(-x[4]*t),cash=x[5];
    double mean=0,xy=0,xx=0;
    const double*b=tab+((int)x[6])*m*7;
    for(int j=0;j<m;j++,b+=7){
        double f1=f*b[0],df=f1-f;
        double price=sprice(b+2,f1,k,t,d,cp);
        mean+=b[1]*price;xy+=b[1]*df*(price-cash);xx+=b[1]*df*df;
    }
    y[0]=mean; y[1]=xy/fmax(xx,1.e-16);
}
// Markov-switching ARIMA(1,1,0) on a roll-adjusted log index.
// State-independent GJR recursions avoid path truncation. Jumps N=min(Pois(lambda),2).
// Input vector: variance target, fast weight, fast and slow persistence, leverage,
// P01, P11, stress multiplier, normal mixture weight, jump rate, AR0, AR1, calm scale.
DEV void filter(const double*p,const double*ret,int n,double*out,double*states) {
    double h=p[0],g=h,b=p[5]/(1.-p[6]+p[5]),prev=0,ll=0;
    for(int i=0;i<n;i++) {
        double r=ret[i],prior=b*p[6]+(1.-b)*p[5];
        double var=p[1]*h+(1.-p[1])*g,prob[2]={0.,0.};
        for(int s=0;s<2;s++){
            double sig=sqrt(var)*(s?p[7]:p[12]);
            double m=p[10+s]*prev,lambda=p[9]*(s?4.:1.);
            double z0=exp(-lambda),z1=lambda*z0;
            double u=p[8],scale=sqrt((1-u)+u*(sq(1.65)+sq(1.30))-sq(1.30*u));
            for(int a=0;a<2;++a){
                double mu=m+sig*((a?-1.30:0.)+1.30*u)/scale;
                double sd=sig*(a?1.65:1.)/scale;
                for(int j=0;j<3;++j){
                    double wt=(a?u:1-u)*(j==0?z0:(j==1?z1:fmax(0.,1-z0-z1)));
                    if(wt==0.)continue;
                    double scalej=sqrt(sd*sd+j*sq(.021));
                    prob[s]+=wt*nd((r-mu+j*.016)/scalej)/scalej;
                }
            }
        }
        double den=fmax(1.e-270,(1-prior)*prob[0]+prior*prob[1]);
        ll-=log(den);
        b=prior*prob[1]/den;
        double err=r-prev*((1-prior)*p[10]+prior*p[11]);
        double shock=sq(err)*((err<0?1.+p[4]:1.-p[4]));
        h=(1.-p[2])*p[0]+(p[2]-.125)*h+.125*shock;
        g=(1.-p[3])*p[0]+(p[3]-.022)*g+.022*shock;
        if(states){
            states[4*i]=h;states[4*i+1]=g;states[4*i+2]=b;states[4*i+3]=ll;
        }
        prev=r;
    }
    out[0]=ll;
}
DEV void dispatch(int op,const double*x,double*y,const double*tab,int m) {
    if(op==0 || op==1) blackrow(x,y,op==0);
    if(op==2) surface(x,y);
    if(op==3) project(x,tab,m,y);
    if(op==4) filter(x,tab,m,y,nullptr);
    if(op==5) filter(x,tab,m,y,y+1);
}
#ifdef __CUDACC_RTC__
extern "C" __global__ void run(int op,int n,int nx,int ny,int m,const double*x,double*y,const double*tab){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n)dispatch(op,x+i*nx,y+i*ny,tab,m);
}
#else
#ifdef _WIN32
#define ABI extern "C" __declspec(dllexport)
#else
#define ABI extern "C" __attribute__((visibility("default")))
#endif
ABI void run(int op,int n,int nx,int ny,int m,const double*x,double*y,const double*tab){
    for(int i=0;i<n;i++)dispatch(op,x+i*nx,y+i*ny,tab,m);
}
#endif
