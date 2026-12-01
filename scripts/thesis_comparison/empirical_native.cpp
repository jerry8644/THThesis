#include <cstddef>
#include <cstdint>
#include <cmath>
// Frozen integer outputs for every legal quantized input, one row per method.
// Reference values are evaluated once from the original unquantized inputs.
extern "C" int summarize(const int64_t* q,const double* exact,size_t n,
 const int64_t* tables,size_t methods,size_t width,int64_t first,
 double* sums,double* maxima,int64_t* argmax){
 for(size_t i=0;i<n;++i)if(q[i]<first || q[i]-first>=int64_t(width))return 1;
 for(size_t m=0;m<methods;++m){
  const int64_t* table=tables+m*width;
  // Multiple independent accumulators reduce summation error and dependencies.
  double a=0,b=0,c=0,d=0,maximum=-1;size_t arg=0,i=0;
  for(;i+3<n;i+=4){
   double e0=std::abs(double(table[q[i]-first])/2048.0-exact[i]);
   double e1=std::abs(double(table[q[i+1]-first])/2048.0-exact[i+1]);
   double e2=std::abs(double(table[q[i+2]-first])/2048.0-exact[i+2]);
   double e3=std::abs(double(table[q[i+3]-first])/2048.0-exact[i+3]);
   a+=e0;b+=e1;c+=e2;d+=e3;
   if(e0>maximum){maximum=e0;arg=i;}
   if(e1>maximum){maximum=e1;arg=i+1;}
   if(e2>maximum){maximum=e2;arg=i+2;}
   if(e3>maximum){maximum=e3;arg=i+3;}
  }
  for(;i<n;++i){double e=std::abs(double(table[q[i]-first])/2048.0-exact[i]);a+=e;if(e>maximum){maximum=e;arg=i;}}
  sums[m]=(a+b)+(c+d);maxima[m]=maximum;argmax[m]=arg;
 }
 return 0;
}
