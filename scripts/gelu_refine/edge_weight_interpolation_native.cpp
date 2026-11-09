#include <cmath>
#include <cstddef>
extern "C" int interpolate(const float* input,float* output,size_t n,int linear,const double* values,const double* slopes,double* bounds){
 double lo=INFINITY,hi=-INFINITY;
 for(size_t i=0;i<n;++i){
  double x=input[i];if(!std::isfinite(x)||x < -64||x > 64)return 1;
  lo=std::fmin(lo,x);hi=std::fmax(hi,x);
  const double z=-std::fabs(x),h=.5;
  int j=static_cast<int>(std::floor((z+64)/h));if(j==128)j=127;
  const double t=(z-(-64+j*h))/h,u=1-t;
  double y;
  if(linear)y=u*values[j]+t*values[j+1];
  else y=u*u*(1+2*t)*values[j]+t*u*u*h*slopes[j]+t*t*(3-2*t)*values[j+1]-t*t*u*h*slopes[j+1];
  output[i]=static_cast<float>(x>0?x+y:y);
 }
 bounds[0]=lo;bounds[1]=hi;return 0;
}
