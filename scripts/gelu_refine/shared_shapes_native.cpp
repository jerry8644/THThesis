#include <algorithm>
#include <cmath>
#include <cstddef>
// mode 1..4: H + w sum alpha P4; mode 8: direct degree-eight residual.
// Outside [-2,4), execute exactly the original Hermite arithmetic.
extern "C" int shared_shapes(const float* input,float* output,size_t size,
 const double* nodes,const double* values,const double* slopes,
 const double* shape,const double* mixing,const double* polynomial,int mode,double* bounds) {
 double lo=INFINITY,hi=-INFINITY;
 for(size_t i=0;i<size;i++) {
  double x=input[i];if(!std::isfinite(x)||x<-64||x>64)return 1;
  lo=std::fmin(lo,x);hi=std::fmax(hi,x);
  int j=std::upper_bound(nodes,nodes+129,x)-nodes-1;if(j==128)--j;
  double h=nodes[j+1]-nodes[j],t=(x-nodes[j])/h,u=1-t;
  double y;
  if(x>=-2&&x<4&&mode==8) {
   const double* p=polynomial+9*(j-62);y=p[8];
   for(int k=7;k>=0;k--)y=y*t+p[k];
  } else {
   y=u*u*(1+2*t)*values[j]+t*u*u*h*slopes[2*j]
    +t*t*(3-2*t)*values[j+1]-t*t*u*h*slopes[2*j+1];
   if(x>=-2&&x<4&&mode>0&&mode<8) {
    double z=0;
    for(int k=0;k<mode;k++) {
     const double* p=shape+5*k;double v=p[4];
     for(int d=3;d>=0;d--)v=v*t+p[d];
     double term=mixing[mode*(j-62)+k]*v;
     z=k==0?term:z+term;
    }
    double w=(t*t)*(u*u);y+=w*z;
   }
  }
  output[i]=static_cast<float>(x>0?x+y:y);
 }
 bounds[0]=lo;bounds[1]=hi;return 0;
}
