#include <algorithm>
#include <cmath>
#include <cstddef>
#include <thread>
#include <vector>
static int workers=1;
extern "C" void set_workers(int n){workers=std::max(1,n);}
struct Run {double left,right,width;int index;};
extern "C" int hermite(const float* input,float* output,std::size_t size,const double* nodes,const double* values,const double* slopes,int cells,double* bounds){
 std::vector<Run> runs;
 for(int j=0;j<cells;++j){double h=nodes[j+1]-nodes[j];if(runs.empty()||runs.back().width!=h)runs.push_back({nodes[j],nodes[j+1],h,j});else runs.back().right=nodes[j+1];}
 int n=std::min(workers,int((size+32767)/32768));n=std::max(1,n);
 std::vector<double> lows(n,INFINITY),highs(n,-INFINITY);std::vector<int> errors(n,0);
 auto work=[&](int w){
  double lo=INFINITY,hi=-INFINITY;
  for(std::size_t i=size*w/n;i<size*(w+1)/n;++i){
   double x=input[i];if(!std::isfinite(x)||x<nodes[0]||x>nodes[cells]){errors[w]=1;break;}
   lo=std::fmin(lo,x);hi=std::fmax(hi,x);
   const Run* region=&runs.back();for(const auto& r:runs)if(x<r.right){region=&r;break;}
   int j=std::min(cells-1,region->index+int(std::floor((x-region->left)/region->width)));
   if(j>0&&x<nodes[j])--j;
   if(j<cells-1&&x>=nodes[j+1])++j;
   const double h=nodes[j+1]-nodes[j],t=(x-nodes[j])/h,u=1-t;
   const double y=u*u*(1+2*t)*values[j]+t*u*u*h*slopes[2*j]+t*t*(3-2*t)*values[j+1]-t*t*u*h*slopes[2*j+1];
   output[i]=static_cast<float>(x>0?x+y:y);
  }
  lows[w]=lo;highs[w]=hi;
 };
 std::vector<std::thread> threads;for(int w=1;w<n;++w)threads.emplace_back(work,w);work(0);for(auto& t:threads)t.join();
 bounds[0]=*std::min_element(lows.begin(),lows.end());bounds[1]=*std::max_element(highs.begin(),highs.end());return *std::max_element(errors.begin(),errors.end());
}
