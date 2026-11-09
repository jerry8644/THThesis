#include <cmath>
#include <cstddef>
#include <cstdint>

// Each channel's rule is fixed before evaluation. Affine channels never run Hermite.
extern "C" int channel_gelu(const float* input, float* output, std::size_t size,
    int channels, const uint8_t* keep, const double* alpha, const double* beta,
    const double* values, const double* slopes, double* bounds) {
    double lo = INFINITY, hi = -INFINITY;
    for (std::size_t i=0; i<size; ++i) {
        const double x=input[i];
        if (!std::isfinite(x) || x < -64 || x > 64) return 1;
        lo=std::fmin(lo,x); hi=std::fmax(hi,x);
        const int c=i%channels;
        if (!keep[c]) { output[i]=static_cast<float>(alpha[c]*x+beta[c]); continue; }
        const double z=-std::fabs(x), h=0.5;
        int j=static_cast<int>(std::floor((z+64)/h));
        if (j==128) j=127;
        const double t=(z-(-64+j*h))/h, u=1-t;
        const double y=u*u*(1+2*t)*values[j]+t*u*u*h*slopes[j]
            +t*t*(3-2*t)*values[j+1]-t*t*u*h*slopes[j+1];
        output[i]=static_cast<float>(x>0 ? x+y : y);
    }
    bounds[0]=lo; bounds[1]=hi;
    return 0;
}
