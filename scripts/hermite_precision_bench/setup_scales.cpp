#include <cstdint>

// h=hn/hd; x, values, derivatives, output all use the same scale A.
// The caller audits the signed 128-bit bounds before calling this kernel.
extern "C" int setup_eval(const int64_t* x, int64_t count,
                          const int64_t* v, const int64_t* m,
                          int64_t cells, int64_t A, int64_t hn,
                          int64_t hd, int64_t* out) {
    if (A<=0 || A>(int64_t(1)<<26) || hn<1 || hn>8 || hd<1 || hd>8
        || (A*hn)%hd || cells*(A*hn/hd)!=128*A) return 1;
    using I=__int128_t;
    const int64_t S=A*hn/hd;
    const I s2=I(S)*S, s3=s2*S, den=I(hd)*s3;
    for(int64_t i=0;i<count;++i) {
        if(x[i]<-64*A || x[i]>64*A) return 2;
        int64_t j=(x[i]+64*A)/S;
        if(j==cells) --j;
        const I d=x[i]+64*A-j*S, d2=d*d, d3=d2*d;
        const I p00=2*d3-3*d2*S+s3, p01=-2*d3+3*d2*S;
        const I p10=d3-2*d2*S+d*s2, p11=d3-d2*S;
        const I n=I(hd)*(I(v[j])*p00+I(v[j+1])*p01)
                 +I(hn)*(I(m[j])*p10+I(m[j+1])*p11);
        I q=n/den;
        if(n<0 && n%den) --q;
        out[i]=int64_t(q);
    }
    return 0;
}
