#include <algorithm>
#include <cmath>
#include <cstddef>
// Nonuniform, possibly asymmetric cells. The positive linear term is added
// after evaluating the small residual, avoiding cancellation in the tails.
extern "C" int hermite(const float* input, float* output, std::size_t size,
 const double* nodes, const double* values, const double* slopes,
 int cells, double* bounds) {
 double lo=INFINITY, hi=-INFINITY;
 for(std::size_t i=0;i<size;++i){
  const double x=input[i];
  if(!std::isfinite(x)||x<nodes[0]||x>nodes[cells]) return 1;
  lo=std::fmin(lo,x); hi=std::fmax(hi,x);
  int j=std::upper_bound(nodes,nodes+cells+1,x)-nodes-1;
  if(j==cells) --j;
  const double h=nodes[j+1]-nodes[j], t=(x-nodes[j])/h, u=1-t;
  const double y=u*u*(1+2*t)*values[j]+t*u*u*h*slopes[2*j]
   +t*t*(3-2*t)*values[j+1]-t*t*u*h*slopes[2*j+1];
  output[i]=static_cast<float>(x>0?x+y:y);
 }
 bounds[0]=lo; bounds[1]=hi; return 0;
}
