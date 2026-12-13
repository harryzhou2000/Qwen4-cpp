    for (const auto& layer : weights_->layers) {
        const auto& g = layer.gdn;
        const auto& a = layer.qsa;
        const auto& s = layer.moe;
        if (g.qkv_z.data) reserve(g.qkv_z);
        else { reserve(g.qkv); reserve(g.z); }
        if (g.ba.data) reserve(g.ba);
        else { reserve(g.b); reserve(g.a); }
        reserve(g.out);
        if (a.qkv.data) reserve(a.qkv);
        else { reserve(a.q); reserve(a.k); reserve(a.v); }
        if (a.idx_qk.data) reserve(a.idx_qk);
        else { reserve(a.idx_q); reserve(a.idx_k); }
        reserve(a.o);
        reserve(s.shared_gate);
        reserve(s.shared_up);
        reserve(s.shared_down);
        for (const auto* hc : {&layer.hc_attn, &layer.hc_mlp}) {
            if (hc->down_inject.data) reserve(hc->down_inject);
            else { reserve(hc->down); reserve(hc->inject); }
            reserve(hc->up);
        }
    }
