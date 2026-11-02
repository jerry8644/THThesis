#include <cmath>
#include <cstddef>
#include <algorithm>
extern "C" int remez_cubic(const float* x, float* y, size_t n, const double* c, double* bounds) {
    double lo=INFINITY, hi=-INFINITY;
    for (size_t i=0;i<n;i++) {
        double z=x[i];
        if (!std::isfinite(z) || z < -64 || z > 64) return 1;
        lo=std::min(lo,z); hi=std::max(hi,z);
        double u=std::abs(z);
        int j=std::min(z<0 ? static_cast<int>(std::ceil(u))-1 : static_cast<int>(u),63);
        double t=u-j;
        const double* p=c+4*j;
        double residual=((p[3]*t+p[2])*t+p[1])*t+p[0];
        y[i]=static_cast<float>(residual+(z>0?z:0.0));
    }
    bounds[0]=lo;bounds[1]=hi;
    return 0;
}
