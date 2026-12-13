// Standalone CPU tests for committed-prefix lookup, bounds and admission.
#include <cassert>
#include <numeric>
#define SEPPIA_CHECK(condition, message) assert(condition)
#include "hybrid_lookup.h"

int main() {
    using seppia::models::qwen4::HistoryLookup;
    std::vector<int32_t> source(192);
    std::iota(source.begin(), source.end(), 100);
    auto request = [&](int len, int remain, int policy) {
        auto h = source;
        h.insert(h.end(), source.begin(), source.begin() + len - 1);
        HistoryLookup lookup(512);
        assert(lookup.prepare(h, source[len-1], remain, policy));
        if (lookup.width) {
            assert(lookup.width <= remain);
            int32_t out[64]{};
            lookup.fill(out);
            assert(std::equal(out, out + lookup.width-1, source.begin() + len));
        } else if (len >= 6) {
            for (int i = 1; i <= 7; ++i) assert(lookup.hint[i] == source[len+i-1]);
        }
        return lookup.width;
    };
    for (int p = 0; p <= 3; ++p) {
        for (int cap = 0; cap <= 70; ++cap) {
            assert(request(5,cap,p)==0);
            assert(request(11,cap,p)==0);
            request(12,cap,p);
            request(16,cap,p);
            request(24,cap,p);
        }
    }
    assert(request(16,64,0)==0);
    assert(request(16,64,1)==32);
    assert(request(12,64,2)==0);
    assert(request(24,64,2)==64);
    assert(request(12,64,3)==8);
    HistoryLookup growing(512);
    std::vector<int32_t> history;
    for (int pass=0; pass<2; ++pass) for (int tok : source) {
        growing.prepare(history,tok,64,0);
        const int len = tok-source.front()+1;
        assert(growing.match == (pass && len>=6 ? std::min(16,len) : 0));
        history.push_back(tok);
    }
    // One anchor per accepted span. A rejection must never expose the guessed future.
    HistoryLookup failed(512);
    history = source;
    history.insert(history.end(),source.begin(),source.begin()+15);
    failed.prepare(history,source[15],64,1);
    assert(failed.width == 32);
    failed.observe(0,9999);
    history.push_back(source[15]);
    assert(failed.prepare(history,9999,64,1));
    assert(failed.match==0 && failed.width==0 && failed.hint[0]==0);
    HistoryLookup prompt_only(512);
    history.clear();
    for (int pass=0; pass<2; ++pass) for (int tok : source) {
        prompt_only.prepare(history,tok,64,4);
        assert(!prompt_only.width && !prompt_only.match);
        history.push_back(tok);
    }
    assert(request(24,64,4)==64);

    // Every new prefix ends with the same 24 IDs and has 63 known successors.
    // Repeated misses must stop taking wide passes in that bucket. Full
    // accepts are censored and must keep the 64-row path open.
    for (bool success : {false, true}) {
        HistoryLookup adaptive(4096);
        history = source;
        for (int i = 0; i < 16; ++i) {
            history.push_back(10000 + i);
            history.insert(history.end(), source.begin(), source.begin() + 23);
            adaptive.prepare(history, source[23], 64, 3);
            assert(adaptive.match == 24);
            if (success || i == 0) assert(adaptive.width == 64);
            if (!success && i == 15) assert(adaptive.width == 8);
            history.push_back(source[23]);
            if (success) {
                adaptive.observe(63, source[24]);
                history.insert(history.end(), source.begin() + 24, source.begin() + 87);
            } else {
                adaptive.observe(0, 20000 + i);
                history.push_back(20000 + i);
                history.insert(history.end(), 64, 30000 + i);
            }
        }
        if (success) assert(adaptive.accepted == 16 * 63 && adaptive.direct == 0);
        else assert(adaptive.wide < 16 && adaptive.direct > 0);
    }
    std::puts("lookup CPU checks passed");
}
