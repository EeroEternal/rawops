// Zero-dependency C++23 ModelSlim W4A8 Safetensors Loader & Cube W4A8 NZ Packer
// for DeepSeek-V4.1-Flash (`deepseek_v41`) on Huawei Ascend 910C & 910B4.
//
// Matches ModelSlim W4A8_DYNAMIC checkpoint format:
//   - `<prefix>.weight`        : I8  [N/2, K] (row-paired signed int4: low nibble = even row, high = odd row)
//   - `<prefix>.weight_scale`  : F32 [N, 1]   (positive finite per-output-channel scale)
//   - `<prefix>.weight_offset` : F32 [N, 1]   (must be all-zero for symmetric signed int4)
//   - `<prefix>.scale_bias`    : F32 [N, G]   (G=1 for w1/w3, G=16 for w2; row-sum == sum(W) * scale * 8)
//
// Packs into rawops Cube W4A8 NZ fractal layout:
//   [E_loc, N/256, K/256, 16(M0=16), 4(K0=64), 16, 32] int8 (col-paired: low = even k, high = odd k)
//   and [E_loc, 2, N] FP32 params (plane 0 = scale, plane 1 = scale_bias).

#pragma once

#include "safetensors.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace dsv41_native {

struct DsV41Config {
    int32_t vocab_size            = 129280;
    int32_t hidden_size           = 5120;
    int32_t moe_intermediate_size = 2304;
    int32_t num_hidden_layers     = 40;
    int32_t num_attention_heads   = 64;
    int32_t head_dim              = 512;
    int32_t q_lora_rank           = 1280;
    int32_t o_lora_rank           = 1024;
    int32_t o_groups              = 8;
    int32_t n_routed_experts      = 384;
    int32_t num_experts_per_tok   = 6;
    float   swiglu_limit          = 10.0f;
    float   routed_scaling_factor = 1.5f;

    bool load_from_dir(const std::string& model_dir) {
        st_loader::JsonVal root;
        if (!st_loader::parse_json_file(model_dir + "/config.json", root)) return false;
        const st_loader::JsonVal* tc = root.get("text_config");
        if (!tc || tc->type != st_loader::JsonVal::J_OBJ) tc = &root;
        auto gi = [&](const char* k, int32_t def) -> int32_t {
            const st_loader::JsonVal* v = tc->get(k);
            return (v && v->type == st_loader::JsonVal::J_NUM) ? static_cast<int32_t>(v->as_i64(def)) : def;
        };
        auto gf = [&](const char* k, float def) -> float {
            const st_loader::JsonVal* v = tc->get(k);
            return (v && v->type == st_loader::JsonVal::J_NUM) ? static_cast<float>(v->as_f64(def)) : def;
        };
        vocab_size            = gi("vocab_size", vocab_size);
        hidden_size           = gi("hidden_size", hidden_size);
        moe_intermediate_size = gi("moe_intermediate_size", moe_intermediate_size);
        num_hidden_layers     = gi("num_hidden_layers", num_hidden_layers);
        num_attention_heads   = gi("num_attention_heads", num_attention_heads);
        head_dim              = gi("head_dim", head_dim);
        q_lora_rank           = gi("q_lora_rank", q_lora_rank);
        o_lora_rank           = gi("o_lora_rank", o_lora_rank);
        o_groups              = gi("o_groups", o_groups);
        n_routed_experts      = gi("n_routed_experts", n_routed_experts);
        num_experts_per_tok   = gi("num_experts_per_tok", num_experts_per_tok);
        swiglu_limit          = gf("swiglu_limit", swiglu_limit);
        routed_scaling_factor = gf("routed_scaling_factor", routed_scaling_factor);
        return hidden_size > 0 && moe_intermediate_size > 0 && num_hidden_layers > 0 &&
               n_routed_experts > 0 && num_experts_per_tok > 0;
    }
};

// Pack unpacked [N, K] signed int4 weights in [-8, 7] into Cube W4A8 NZ layout:
// [N/256, K/256, 16(M0=16), 4(K0=64), 16, 32] int8 (2 col nibbles/byte: low=even k, high=odd k).
inline bool pack_cube_w4_nz(const int8_t* w_nk, int32_t N, int32_t K, int8_t* dst) {
    if (!w_nk || !dst || N <= 0 || K <= 0 || (N & 255) != 0 || (K & 255) != 0) return false;
    const int32_t nt256 = N / 256;
    const int32_t kt256 = K / 256;
    size_t idx = 0;
    for (int32_t nt = 0; nt < nt256; ++nt) {
        for (int32_t kt = 0; kt < kt256; ++kt) {
            for (int32_t nb = 0; nb < 16; ++nb) {
                for (int32_t kb = 0; kb < 4; ++kb) {
                    for (int32_t m0 = 0; m0 < 16; ++m0) {
                        int32_t row = nt * 256 + nb * 16 + m0;
                        const int8_t* wrow = w_nk + static_cast<size_t>(row) * K + kt * 256 + kb * 64;
                        for (int32_t b = 0; b < 32; ++b) {
                            uint8_t lo = static_cast<uint8_t>(wrow[2 * b]) & 0x0Fu;
                            uint8_t hi = static_cast<uint8_t>(wrow[2 * b + 1]) & 0x0Fu;
                            dst[idx++] = static_cast<int8_t>(lo | (hi << 4));
                        }
                    }
                }
            }
        }
    }
    return true;
}

// Unpack one ModelSlim W4A8 matrix (`<key>.weight` [N/2, K] I8 + `.weight_scale` + `.weight_offset` + `.scale_bias`)
// into unpacked signed int4 `w_nk` [N, K], per-row `scale_f32` [N], and per-row `bias_f32` [N].
inline bool unpack_modelslim_w4a8_matrix(
    st_loader::SafetensorsRepo& repo,
    const std::string& key,
    int32_t N,
    int32_t K,
    std::vector<int8_t>& w_nk,
    std::vector<float>& scale_f32,
    std::vector<float>& bias_f32)
{
    if (N <= 0 || K <= 0 || (N & 1) != 0) return false;
    std::vector<int8_t> packed;
    if (!repo.read_i8_2d(key + ".weight", N / 2, K, packed)) return false;

    if (!repo.read_f32_per_row_slice(key + ".weight_scale", N, 0, N, scale_f32)) return false;
    for (float s : scale_f32) {
        if (!(s > 0.0f) || !std::isfinite(s)) return false;
    }

    if (repo.has(key + ".weight_offset")) {
        std::vector<float> off;
        if (!repo.read_f32_per_row_slice(key + ".weight_offset", N, 0, N, off)) return false;
        for (float z : off) {
            if (z != 0.0f) return false;
        }
    }

    // Read scale_bias [N, G] F32 (G=1 for w1/w3, G=16 for w2) and sum across dim 1
    const uint8_t* sb_ptr = nullptr;
    st_loader::TensorMeta sb_tm;
    if (!repo.lookup(key + ".scale_bias", sb_ptr, sb_tm)) return false;
    if (sb_tm.shape.empty() || sb_tm.shape[0] != N) return false;
    int64_t sb_cols = 1;
    for (size_t i = 1; i < sb_tm.shape.size(); ++i) {
        if (sb_tm.shape[i] <= 0 || sb_tm.shape[i] > INT64_MAX / sb_cols) return false;
        sb_cols *= sb_tm.shape[i];
    }
    if (sb_cols > INT64_MAX / static_cast<int64_t>(N)) return false;
    std::vector<float> sb_raw;
    if (!repo.read_f32_slice0(key + ".scale_bias", 0, N, sb_raw) ||
        static_cast<int64_t>(sb_raw.size()) != static_cast<int64_t>(N) * sb_cols) {
        return false;
    }
    bias_f32.resize(static_cast<size_t>(N));
    for (int32_t r = 0; r < N; ++r) {
        double sum = 0.0;
        for (int64_t c = 0; c < sb_cols; ++c) {
            float v = sb_raw[static_cast<size_t>(r) * static_cast<size_t>(sb_cols) + static_cast<size_t>(c)];
            if (!std::isfinite(v)) return false;
            sum += static_cast<double>(v);
        }
        float sum_f = static_cast<float>(sum);
        if (!std::isfinite(sum_f)) return false;
        bias_f32[static_cast<size_t>(r)] = sum_f;
    }

    // Unpack row-paired signed INT4 nibbles: even row = low nibble, odd row = high nibble
    w_nk.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
    const int32_t half_n = N / 2;
    for (int32_t hr = 0; hr < half_n; ++hr) {
        const int8_t* src = packed.data() + static_cast<size_t>(hr) * static_cast<size_t>(K);
        int8_t* dst0 = w_nk.data() + static_cast<size_t>(2 * hr) * static_cast<size_t>(K);
        int8_t* dst1 = w_nk.data() + static_cast<size_t>(2 * hr + 1) * static_cast<size_t>(K);
        int32_t sum0 = 0, sum1 = 0;
        for (int32_t c = 0; c < K; ++c) {
            uint8_t u = static_cast<uint8_t>(src[c]);
            int8_t lo = static_cast<int8_t>(static_cast<int>((u & 0x0Fu) ^ 0x08u) - 8);
            int8_t hi = static_cast<int8_t>(static_cast<int>(((u >> 4) & 0x0Fu) ^ 0x08u) - 8);
            dst0[c] = lo;
            dst1[c] = hi;
            sum0 += lo;
            sum1 += hi;
        }
        // Verify ModelSlim activation compensation: bias == sum(W) * scale * 8 (reject non-finite/overflow)
        double exp0_d = static_cast<double>(sum0) * static_cast<double>(scale_f32[static_cast<size_t>(2 * hr)]) * 8.0;
        double exp1_d = static_cast<double>(sum1) * static_cast<double>(scale_f32[static_cast<size_t>(2 * hr + 1)]) * 8.0;
        float exp0 = static_cast<float>(exp0_d);
        float exp1 = static_cast<float>(exp1_d);
        float b0 = bias_f32[static_cast<size_t>(2 * hr)];
        float b1 = bias_f32[static_cast<size_t>(2 * hr + 1)];
        if (!std::isfinite(exp0) || !std::isfinite(exp1) || !std::isfinite(b0) || !std::isfinite(b1)) {
            std::fprintf(stderr, "[dsv41_loader] non-finite scale_bias in %s row %d/%d\n",
                         key.c_str(), 2 * hr, 2 * hr + 1);
            return false;
        }
        double tol0 = std::max(1e-3, 2e-3 * std::fabs(exp0_d));
        double tol1 = std::max(1e-3, 2e-3 * std::fabs(exp1_d));
        if (!(std::fabs(static_cast<double>(b0) - exp0_d) <= tol0) ||
            !(std::fabs(static_cast<double>(b1) - exp1_d) <= tol1)) {
            std::fprintf(stderr, "[dsv41_loader] scale_bias mismatch in %s row %d/%d: got (%g,%g) exp (%g,%g)\n",
                         key.c_str(), 2 * hr, 2 * hr + 1, b0, b1, exp0, exp1);
            return false;
        }
    }
    return true;
}

struct PackedW4LayerExperts {
    std::vector<int8_t> w13_nz;  // [E_loc, (2*I)*H/2]
    std::vector<float>  w13_sc;  // [E_loc, 2, 2*I]
    std::vector<int8_t> w2_nz;   // [E_loc, H*I/2]
    std::vector<float>  w2_sc;   // [E_loc, 2, H]
    // Optional unpacked copies for CPU parity verification on small subset
    std::vector<std::vector<int8_t>> w13_unpacked;
    std::vector<std::vector<int8_t>> w2_unpacked;
};

// Load local experts [e_lo, e_lo + E_loc) of layer `layer_idx` directly into Cube W4A8 NZ + [E_loc, 2, N] params.
inline bool load_dsv41_layer_w4a8_experts(
    st_loader::SafetensorsRepo& repo,
    int32_t layer_idx,
    int32_t e_lo,
    int32_t E_loc,
    int32_t H,
    int32_t I,
    PackedW4LayerExperts& out,
    bool keep_unpacked_for_ref = false)
{
    if (layer_idx < 0 || e_lo < 0 || E_loc <= 0 || H <= 0 || I <= 0 || (H & 255) != 0 || (I & 255) != 0) return false;
    const size_t w13_e_bytes = static_cast<size_t>(2 * I) * static_cast<size_t>(H) / 2;
    const size_t w2_e_bytes  = static_cast<size_t>(H) * static_cast<size_t>(I) / 2;
    out.w13_nz.resize(static_cast<size_t>(E_loc) * w13_e_bytes);
    out.w13_sc.resize(static_cast<size_t>(E_loc) * 2 * static_cast<size_t>(2 * I));
    out.w2_nz.resize(static_cast<size_t>(E_loc) * w2_e_bytes);
    out.w2_sc.resize(static_cast<size_t>(E_loc) * 2 * static_cast<size_t>(H));
    if (keep_unpacked_for_ref) {
        out.w13_unpacked.resize(static_cast<size_t>(E_loc));
        out.w2_unpacked.resize(static_cast<size_t>(E_loc));
    }

    std::vector<int8_t> w1, w3, w13_cat, w2;
    std::vector<float> s1, b1, s3, b3, s2, b2;
    w13_cat.resize(static_cast<size_t>(2 * I) * static_cast<size_t>(H));

    for (int32_t e = 0; e < E_loc; ++e) {
        std::string ep = "layers." + std::to_string(layer_idx) + ".ffn.experts." + std::to_string(e_lo + e) + ".";
        if (!unpack_modelslim_w4a8_matrix(repo, ep + "w1", I, H, w1, s1, b1)) return false;
        if (!unpack_modelslim_w4a8_matrix(repo, ep + "w3", I, H, w3, s3, b3)) return false;
        if (!unpack_modelslim_w4a8_matrix(repo, ep + "w2", H, I, w2, s2, b2)) return false;

        std::memcpy(w13_cat.data(), w1.data(), w1.size());
        std::memcpy(w13_cat.data() + w1.size(), w3.data(), w3.size());
        if (!pack_cube_w4_nz(w13_cat.data(), 2 * I, H, out.w13_nz.data() + static_cast<size_t>(e) * w13_e_bytes)) {
            return false;
        }
        if (!pack_cube_w4_nz(w2.data(), H, I, out.w2_nz.data() + static_cast<size_t>(e) * w2_e_bytes)) {
            return false;
        }

        float* dst_s13 = out.w13_sc.data() + static_cast<size_t>(e) * 2 * (2 * I);
        std::memcpy(dst_s13, s1.data(), static_cast<size_t>(I) * 4);
        std::memcpy(dst_s13 + I, s3.data(), static_cast<size_t>(I) * 4);
        std::memcpy(dst_s13 + 2 * I, b1.data(), static_cast<size_t>(I) * 4);
        std::memcpy(dst_s13 + 3 * I, b3.data(), static_cast<size_t>(I) * 4);

        float* dst_s2 = out.w2_sc.data() + static_cast<size_t>(e) * 2 * H;
        std::memcpy(dst_s2, s2.data(), static_cast<size_t>(H) * 4);
        std::memcpy(dst_s2 + H, b2.data(), static_cast<size_t>(H) * 4);

        if (keep_unpacked_for_ref) {
            out.w13_unpacked[static_cast<size_t>(e)] = w13_cat;
            out.w2_unpacked[static_cast<size_t>(e)]  = w2;
        }
    }
    return true;
}

// Exact CPU float reference for ModelSlim W4A8 MoE (`qmax=127`, clamped SwiGLU).
inline void cpu_dsv41_moe_w4a8_ref(
    const std::vector<uint16_t>& h_x,
    const std::vector<int32_t>& h_ids,
    const std::vector<float>& h_tw,
    const PackedW4LayerExperts& exp,
    int32_t T, int32_t H, int32_t I, int32_t e_lo, int32_t E_loc, int32_t top_k,
    float swiglu_limit,
    std::vector<float>& out_ref)
{
    constexpr float qmax = 127.0f;
    out_ref.assign(static_cast<size_t>(T) * static_cast<size_t>(H), 0.0f);
    std::vector<int32_t> xq(static_cast<size_t>(H));
    std::vector<float> act(static_cast<size_t>(I));
    std::vector<int32_t> aq(static_cast<size_t>(I));

    for (int32_t t = 0; t < T; ++t) {
        float amax = 0.0f;
        for (int32_t h = 0; h < H; ++h) {
            amax = std::max(amax, std::fabs(st_loader::bf16_to_f32(h_x[static_cast<size_t>(t) * H + h])));
        }
        if (amax < 1e-8f) amax = 1e-8f;
        float x_sc = amax / qmax;
        float inv_x = qmax / amax;
        for (int32_t h = 0; h < H; ++h) {
            float v = st_loader::bf16_to_f32(h_x[static_cast<size_t>(t) * H + h]);
            xq[static_cast<size_t>(h)] = static_cast<int32_t>(std::nearbyint(std::clamp(v * inv_x, -qmax, qmax)));
        }

        for (int32_t k = 0; k < top_k; ++k) {
            int32_t le = h_ids[static_cast<size_t>(t) * top_k + k] - e_lo;
            if (le < 0 || le >= E_loc) continue;
            float tw = h_tw[static_cast<size_t>(t) * top_k + k];
            const auto& w13 = exp.w13_unpacked[static_cast<size_t>(le)];
            const float* s13 = exp.w13_sc.data() + static_cast<size_t>(le) * 2 * (2 * I);
            for (int32_t i = 0; i < I; ++i) {
                int32_t sg = 0, su = 0;
                const int8_t* wg = w13.data() + static_cast<size_t>(i) * H;
                const int8_t* wu = w13.data() + static_cast<size_t>(I + i) * H;
                for (int32_t h = 0; h < H; ++h) {
                    sg += static_cast<int32_t>(wg[h]) * xq[static_cast<size_t>(h)];
                    su += static_cast<int32_t>(wu[h]) * xq[static_cast<size_t>(h)];
                }
                float g = static_cast<float>(sg) * s13[i] * x_sc;
                float u = static_cast<float>(su) * s13[I + i] * x_sc;
                if (swiglu_limit > 0.0f) {
                    g = std::min(g, swiglu_limit);
                    u = std::clamp(u, -swiglu_limit, swiglu_limit);
                }
                float sig = 1.0f / (1.0f + std::exp(std::min(-g, 80.0f)));
                act[static_cast<size_t>(i)] = g * sig * u;
            }
            float am2 = 0.0f;
            for (int32_t i = 0; i < I; ++i) am2 = std::max(am2, std::fabs(act[static_cast<size_t>(i)]));
            if (am2 < 1e-8f) am2 = 1e-8f;
            float a2_sc = am2 / qmax;
            float inv_a2 = qmax / am2;
            for (int32_t i = 0; i < I; ++i) {
                aq[static_cast<size_t>(i)] = static_cast<int32_t>(
                    std::nearbyint(std::clamp(act[static_cast<size_t>(i)] * inv_a2, -qmax, qmax)));
            }
            const auto& w2 = exp.w2_unpacked[static_cast<size_t>(le)];
            const float* s2 = exp.w2_sc.data() + static_cast<size_t>(le) * 2 * H;
            for (int32_t h = 0; h < H; ++h) {
                int32_t acc = 0;
                const int8_t* w2r = w2.data() + static_cast<size_t>(h) * I;
                for (int32_t i = 0; i < I; ++i) acc += static_cast<int32_t>(w2r[i]) * aq[static_cast<size_t>(i)];
                out_ref[static_cast<size_t>(t) * H + h] += tw * a2_sc * static_cast<float>(acc) * s2[h];
            }
        }
    }
}

}  // namespace dsv41_native
