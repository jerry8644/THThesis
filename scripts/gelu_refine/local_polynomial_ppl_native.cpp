#include <cmath>
#include <cstddef>
extern "C" int local_polynomial(const float* x, float* y, size_t n,
                                const double* coeff, int degree, int width) {
    const int cells=6/width;
    for(size_t i=0;i<n;++i){
        const double z=x[i];
        if(!std::isfinite(z)) return 1;
        if(z < -4.0 || z > 2.0) continue; // y already holds exact PyTorch GELU
        int j=static_cast<int>(std::floor((z+4.0)/width));
        if(j==cells) j=cells-1;
        const double t=(z-(-4.0+j*width))/width;
        const double* c=coeff+j*(degree+1);
        double v=c[degree];
        for(int k=degree-1;k>=0;--k) v=v*t+c[k];
        y[i]=static_cast<float>(v);
    }
    return 0;
}
