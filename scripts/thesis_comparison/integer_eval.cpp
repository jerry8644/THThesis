#include <cstdint>
#include <cstddef>
// rows: kind,left,width,c0,c1,c2,c3,left_value,right_value.
extern "C" int evaluate(const int64_t* rows,size_t n,int64_t lo,int64_t hi,int64_t* out){
  size_t j=0;
  for(int64_t x=lo;x<=hi;++x){
    while(j+1<n && x>=rows[(j+1)*9+1])++j;
    const int64_t* r=rows+9*j;int64_t t=x-r[1],w=r[2];
    if(t<0 || t>w)return 1;
    if(t==0){out[x-lo]=r[7];continue;}
    if(t==w){out[x-lo]=r[8];continue;}
    __int128 tt=t,ww=w;
    __int128 num=(__int128)r[3]*ww*ww*ww+(__int128)r[4]*tt*ww*ww+(__int128)r[5]*tt*tt*ww+(__int128)r[6]*tt*tt*tt;
    __int128 den=128*ww*ww*ww;
    __int128 y=num/den;if(num%den<0)--y;
    out[x-lo]=(int64_t)y;
  }
  return 0;
}
