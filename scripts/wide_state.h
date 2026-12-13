// Seppia modification. See Seppia-LICENSE.txt.
struct alignas(16) WideDelta {
    __nv_bfloat16 raw[64][8192];
    __nv_bfloat16 conv[64][8192];
    float gate[64][32];
    float beta[64][32];
};

struct alignas(16) WideTape {
    WideDelta delta[30];
    __nv_bfloat16 ple[64][8192];
    __nv_bfloat16 index[10][64][128];
    __nv_bfloat16 out[64][4096];
};

struct WideHistory {
    float* conv[30];
    float* ple;
    float* tail[10];
    int pos;
    int keep;
};

void save_delta(WideDelta* dst, const __nv_bfloat16* raw, int stride,
                const __nv_bfloat16* conv, const float* gate, const float* beta,
                int rows, cudaStream_t stream);
void restore_history(const WideTape* tape, const WideHistory& dest, cudaStream_t stream);
