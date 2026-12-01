// GMP binary floats: 384 bits (>115 decimal digits), no input quantization.
#include <gmp.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
#include <unordered_map>

struct Big {
    mpf_t v;
    Big(){mpf_init2(v,384);}
    Big(const Big& b){mpf_init2(v,384);mpf_set(v,b.v);}
    Big& operator=(const Big& b){mpf_set(v,b.v);return *this;}
    ~Big(){mpf_clear(v);}
};
static std::vector<std::vector<Big>> coefficients;
static std::unordered_map<uint32_t,Big> cache;
static uint64_t hits=0,misses=0;

extern "C" int initialize(const char* path) {
    std::ifstream in(path);
    if(!in) return 1;
    coefficients.clear();cache.clear();
    for(int j=0;j<256;j++){
        int n;in>>n;
        if(n<1 || n>512)return 2;
        coefficients.emplace_back(n);
        for(auto& x:coefficients.back()){
            std::string s;in>>s;
            if(mpf_set_str(x.v,s.c_str(),10))return 3;
        }
    }
    return in ? 0:4;
}

static void eval(float xf,Big& result,Big& z,Big& scratch,Big& factor){
    float neg=-std::fabs(xf);
    int j=std::min(255, int(std::floor(double(neg)*4))+256);
    // Convert first, then form coordinates in GMP. Subtracting the midpoint
    // in double can lose low bits for float32 inputs extremely close to zero.
    mpf_set_d(z.v,double(neg));
    mpf_set_d(scratch.v,-64+(j+.5)*.25);
    mpf_sub(z.v,z.v,scratch.v);mpf_mul_2exp(z.v,z.v,2);
    const auto& q=coefficients[j];
    mpf_set(result.v,q.back().v);
    for(int k=int(q.size())-2;k>=0;k--){
        mpf_mul(result.v,result.v,z.v);
        mpf_add(result.v,result.v,q[k].v);
    }
    mpf_mul(factor.v,z.v,z.v);
    mpf_set_d(scratch.v,.25);
    mpf_sub(factor.v,scratch.v,factor.v);
    mpf_mul(factor.v,factor.v,factor.v);
    mpf_mul(result.v,result.v,factor.v);
    mpf_abs(result.v,result.v);
}

extern "C" int evaluate(const float* values,size_t size,const char* dest){
    std::array<Big,512> sums,maxima,positions;
    std::array<uint64_t,512> counts{};
    uint64_t below=0,above=0;
    Big e,z,scratch,factor,direct_sum,direct_position;
    for(size_t i=0;i<size;i++){
        float x=values[i];
        if(!std::isfinite(x))return 5;
        if(x < -64){below++;continue;}
        if(x > 64){above++;continue;}
        int j=std::min(511,int(std::floor(double(x)*4))+256);
        uint32_t key;std::memcpy(&key,&x,4);key&=0x7fffffff;
        auto found=cache.find(key);
        if(found!=cache.end()){
            mpf_set(e.v,found->second.v);hits++;
            mpf_set_d(z.v,double(x));mpf_set_d(scratch.v,-64+j*.25);
            mpf_sub(z.v,z.v,scratch.v);mpf_mul_2exp(z.v,z.v,2);
            mpf_ui_sub(scratch.v,1,z.v);
            mpf_mul(factor.v,z.v,scratch.v);mpf_mul(factor.v,factor.v,factor.v);
        }else{
            eval(x,e,z,scratch,factor);misses++;
            // Bounded memoization; clearing changes cost, never sample counts.
            if(cache.size()>=2000000)cache.clear();
            cache.emplace(key,e);
        }
        counts[j]++;
        mpf_add(sums[j].v,sums[j].v,e.v);
        mpf_add(positions[j].v,positions[j].v,factor.v);
        mpf_add(direct_sum.v,direct_sum.v,e.v);
        mpf_add(direct_position.v,direct_position.v,factor.v);
        if(mpf_cmp(e.v,maxima[j].v)>0)mpf_set(maxima[j].v,e.v);
    }
    FILE* out=fopen(dest,"w");if(!out)return 6;
    fprintf(out,"interval,count,sum_abs_error,max_abs_error,sum_position\n");
    for(int j=0;j<512;j++)gmp_fprintf(out,"%d,%llu,%.100Fe,%.100Fe,%.100Fe\n",j,
        (unsigned long long)counts[j],sums[j].v,maxima[j].v,positions[j].v);
    fclose(out);
    FILE* meta=fopen((std::string(dest)+".json").c_str(),"w");
    if(!meta)return 7;
    gmp_fprintf(meta,"{\"below\":%llu,\"above\":%llu,\"cache_hits\":%llu,\"cache_misses\":%llu,\"direct_sum_abs_error\":\"%.100Fe\",\"direct_sum_position\":\"%.100Fe\"}",
        (unsigned long long)below,(unsigned long long)above,(unsigned long long)hits,(unsigned long long)misses,direct_sum.v,direct_position.v);
    fclose(meta);
    return 0;
}

extern "C" int evaluate_one(float x,char* buffer,size_t size){
    if(!std::isfinite(x)||std::fabs(x)>64)return 1;
    Big e,z,scratch,factor;eval(x,e,z,scratch,factor);
    gmp_snprintf(buffer,size,"%.100Fe",e.v);
    return 0;
}

extern "C" const char* gmp_version_string(){return gmp_version;}
