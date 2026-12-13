// Compare K, V matrix loads and warp-private group positions with packed INT8 KV.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "kernels_iq_sm86.cuh"

using namespace q4iq;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));
        std::exit(1);
    }
}

template<class T> T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    check(cudaMalloc(&p, v.size()*sizeof(T)));
    check(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template<int Tile>
static void compare(int rows, int pos, int splits, const __nv_bfloat16* q,
                    const int8_t* k, const int8_t* v, const half* ks, const half* vs,
                    const int* groups, float* o, std::vector<float>& ref) {
    const size_t n = size_t(rows)*16*splits;
    auto m = o + n*256, l = m+n;
    std::vector<float> out(n*258);
    check(cudaMemset(o, 0x70+Tile, out.size()*sizeof(float)));
    k_qsa_gqa8_f16tc_iq<1,true,Tile><<<dim3(rows,2,splits),128>>>(
        q,k,v,ks,vs,groups,o,m,l,nullptr,pos,splits);
    check(cudaGetLastError());
    check(cudaMemcpy(out.data(),o,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
    if (Tile == 0) ref=out;
    else if (std::memcmp(ref.data(),out.data(),out.size()*sizeof(float))) {
        std::fprintf(stderr,"Mismatch at pos=%d rows=%d split=%d tile=%d\n",pos,rows,splits,Tile);
        std::exit(1);
    }
}

int main() {
    constexpr int len=32768+2048;
    std::mt19937 rng(42);
    std::vector<int8_t> kv(2*len*2*256);
    std::vector<half> sc(kv.size()/32);
    std::vector<__nv_bfloat16> q(2048*16*256);
    std::vector<int> g(2048*512);
    for (auto& x:kv) x=int(rng()%256)-128;
    for (auto& x:sc) x=__float2half((rng()%64)*0.00025f);
    for (auto& x:q) x=__float2bfloat16((int(rng()%201)-100)*0.01f);
    for (auto& x:g) x=int(rng()%8192);
    auto dk=upload(kv), dv=dk+kv.size()/2;
    auto dks=upload(sc), dvs=dks+sc.size()/2;
    auto dq=upload(q);
    auto dg=upload(g);
    float* o=nullptr;
    check(cudaMalloc(&o,2048*16*258*sizeof(float)));
    for(int pos: {32768,32767,0,2031,8193}) {
        int rows=pos==32768 ? 2048 : pos==8193 ? 8 : 67;
        int splits=rows==8 ? 16 : 1;
        const int* ids=pos==0 || pos==2031 ? nullptr : dg;
        if(pos==8193) {
            for(auto& x:g) x=(rng()%10==0) ? -1 : int(rng()%2048);
            check(cudaMemcpy(dg,g.data(),g.size()*sizeof(int),cudaMemcpyHostToDevice));
        }
        std::vector<float> ref;
        compare<0>(rows,pos,splits,dq,dk,dv,dks,dvs,ids,o,ref);
        compare<1>(rows,pos,splits,dq,dk,dv,dks,dvs,ids,o,ref);
        compare<2>(rows,pos,splits,dq,dk,dv,dks,dvs,ids,o,ref);
        std::printf("Matched %zu floats twice at pos=%d rows=%d splits=%d\n",ref.size(),pos,rows,splits);
    }
    for(void* p: std::vector<void*>{dk,dks,dq,dg,o}) check(cudaFree(p));
}
