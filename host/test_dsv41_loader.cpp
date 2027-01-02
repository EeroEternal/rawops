// Repeatable host unit test for host/dsv41_w4a8_loader.hpp (ModelSlim W4A8 unpack, bias verify, Cube NZ pack).
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Ihost host/test_dsv41_loader.cpp -o /var/tmp/test_dsv41_loader && /var/tmp/test_dsv41_loader

#include "dsv41_w4a8_loader.hpp"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

struct TBlob {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

template <typename T>
std::vector<uint8_t> to_b(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

bool write_repo(const std::string& dir, const std::vector<TBlob>& blobs) {
    std::string hdr = "{";
    size_t off = 0;
    for (size_t i = 0; i < blobs.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + blobs[i].name + "\":{\"dtype\":\"" + blobs[i].dtype + "\",\"shape\":[";
        for (size_t j = 0; j < blobs[i].shape.size(); ++j) {
            if (j) hdr += ",";
            hdr += std::to_string(blobs[i].shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," +
               std::to_string(off + blobs[i].bytes.size()) + "]}";
        off += blobs[i].bytes.size();
    }
    hdr += "}";

    std::ofstream sf(dir + "/s0.safetensors", std::ios::binary);
    if (!sf) return false;
    uint64_t hlen = static_cast<uint64_t>(hdr.size());
    sf.write(reinterpret_cast<const char*>(&hlen), 8);
    sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& b : blobs) sf.write(reinterpret_cast<const char*>(b.bytes.data()), static_cast<std::streamsize>(b.bytes.size()));
    sf.close();

    std::ofstream idx(dir + "/quant_model_weights.safetensors.index.json");
    if (!idx) return false;
    idx << "{\"weight_map\":{";
    for (size_t i = 0; i < blobs.size(); ++i) {
        if (i) idx << ",";
        idx << "\"" << blobs[i].name << "\":\"s0.safetensors\"";
    }
    idx << "}}";
    return true;
}

#define CHECK(c, m) do { if (!(c)) { std::fprintf(stderr, "FAIL: %s (line %d)\n", m, __LINE__); return 1; } } while (0)

}  // namespace

int main() {
    char tmpl[] = "/var/tmp/rawops_ds41_test_XXXXXX";
    char* dc = ::mkdtemp(tmpl);
    CHECK(dc != nullptr, "mkdtemp");
    std::string dir(dc);

    constexpr int32_t N = 256, K = 256;
    std::vector<int8_t> w_ref(N * K);
    for (int32_t r = 0; r < N; ++r)
        for (int32_t c = 0; c < K; ++c)
            w_ref[r * K + c] = static_cast<int8_t>(((r * 13 + c * 7) % 15) - 7);

    // ModelSlim row-paired pack: [N/2, K]
    std::vector<int8_t> packed((N / 2) * K);
    for (int32_t hr = 0; hr < N / 2; ++hr) {
        for (int32_t c = 0; c < K; ++c) {
            uint8_t lo = static_cast<uint8_t>(w_ref[(2 * hr) * K + c]) & 0x0Fu;
            uint8_t hi = static_cast<uint8_t>(w_ref[(2 * hr + 1) * K + c]) & 0x0Fu;
            packed[hr * K + c] = static_cast<int8_t>(lo | (hi << 4));
        }
    }
    std::vector<float> sc(N), off_z(N, 0.0f), off_nz(N, 1.0f), sb1(N), sb16(N * 16), sb_bad(N, 999.0f);
    std::vector<float> sb_sum_ovf(N * 2, FLT_MAX * 0.75f);  // each finite, sum overflows float to +inf
    std::vector<float> sc_huge(N, FLT_MAX * 0.5f);          // finite, but sum(W)*scale*8 overflows float to +inf
    std::vector<int8_t> packed_ones((N / 2) * K, 0x11);     // all +1 nibbles -> non-zero row sum = K = 256
    for (int32_t r = 0; r < N; ++r) {
        sc[r] = 0.01f + 0.0001f * r;
        int32_t wsum = 0;
        for (int32_t c = 0; c < K; ++c) wsum += w_ref[r * K + c];
        float b = static_cast<float>(wsum) * sc[r] * 8.0f;
        sb1[r] = b;
        for (int32_t g = 0; g < 16; ++g) sb16[r * 16 + g] = b / 16.0f;
    }

    std::vector<TBlob> blobs = {
        {"layers.0.ffn.experts.0.w1.weight", "I8", {N / 2, K}, to_b(packed)},
        {"layers.0.ffn.experts.0.w1.weight_scale", "F32", {N, 1}, to_b(sc)},
        {"layers.0.ffn.experts.0.w1.weight_offset", "F32", {N, 1}, to_b(off_z)},
        {"layers.0.ffn.experts.0.w1.scale_bias", "F32", {N, 1}, to_b(sb1)},

        {"layers.0.ffn.experts.0.w3.weight", "I8", {N / 2, K}, to_b(packed)},
        {"layers.0.ffn.experts.0.w3.weight_scale", "F32", {N, 1}, to_b(sc)},
        {"layers.0.ffn.experts.0.w3.weight_offset", "F32", {N, 1}, to_b(off_z)},
        {"layers.0.ffn.experts.0.w3.scale_bias", "F32", {N, 1}, to_b(sb1)},

        {"layers.0.ffn.experts.0.w2.weight", "I8", {N / 2, K}, to_b(packed)},
        {"layers.0.ffn.experts.0.w2.weight_scale", "F32", {N, 1}, to_b(sc)},
        {"layers.0.ffn.experts.0.w2.weight_offset", "F32", {N, 1}, to_b(off_z)},
        {"layers.0.ffn.experts.0.w2.scale_bias", "F32", {N, 16}, to_b(sb16)},

        {"bad_bias.weight", "I8", {N / 2, K}, to_b(packed)},
        {"bad_bias.weight_scale", "F32", {N, 1}, to_b(sc)},
        {"bad_bias.weight_offset", "F32", {N, 1}, to_b(off_z)},
        {"bad_bias.scale_bias", "F32", {N, 1}, to_b(sb_bad)},

        {"bad_off.weight", "I8", {N / 2, K}, to_b(packed)},
        {"bad_off.weight_scale", "F32", {N, 1}, to_b(sc)},
        {"bad_off.weight_offset", "F32", {N, 1}, to_b(off_nz)},
        {"bad_off.scale_bias", "F32", {N, 1}, to_b(sb1)},

        {"bad_sum_ovf.weight", "I8", {N / 2, K}, to_b(packed_ones)},
        {"bad_sum_ovf.weight_scale", "F32", {N, 1}, to_b(sc)},
        {"bad_sum_ovf.weight_offset", "F32", {N, 1}, to_b(off_z)},
        {"bad_sum_ovf.scale_bias", "F32", {N, 2}, to_b(sb_sum_ovf)},

        {"bad_exp_ovf.weight", "I8", {N / 2, K}, to_b(packed_ones)},
        {"bad_exp_ovf.weight_scale", "F32", {N, 1}, to_b(sc_huge)},
        {"bad_exp_ovf.weight_offset", "F32", {N, 1}, to_b(off_z)},
        {"bad_exp_ovf.scale_bias", "F32", {N, 1}, to_b(sc_huge)},
    };
    CHECK(write_repo(dir, blobs), "write_repo");

    st_loader::SafetensorsRepo repo;
    CHECK(repo.open(dir), "open repo");

    std::vector<int8_t> w_out;
    std::vector<float> s_out, b_out;
    CHECK(dsv41_native::unpack_modelslim_w4a8_matrix(repo, "layers.0.ffn.experts.0.w1", N, K, w_out, s_out, b_out), "unpack w1 [N,1]");
    CHECK(w_out == w_ref, "exact nibble unpack w1");
    CHECK(dsv41_native::unpack_modelslim_w4a8_matrix(repo, "layers.0.ffn.experts.0.w2", N, K, w_out, s_out, b_out), "unpack w2 [N,16]");
    CHECK(w_out == w_ref, "exact nibble unpack w2");

    // Full layer loader + Cube NZ pack
    dsv41_native::PackedW4LayerExperts exp;
    CHECK(dsv41_native::load_dsv41_layer_w4a8_experts(repo, 0, 0, 1, K, N, exp, true), "load_dsv41_layer_w4a8_experts");
    CHECK(exp.w13_nz.size() == static_cast<size_t>(2 * N) * K / 2, "w13_nz size");
    CHECK(exp.w2_nz.size() == static_cast<size_t>(K) * N / 2, "w2_nz size");
    CHECK(exp.w13_sc.size() == static_cast<size_t>(4 * N), "w13_sc size");

    // Negative rejections
    CHECK(!dsv41_native::unpack_modelslim_w4a8_matrix(repo, "bad_bias", N, K, w_out, s_out, b_out), "bad scale_bias rejected");
    CHECK(!dsv41_native::unpack_modelslim_w4a8_matrix(repo, "bad_off", N, K, w_out, s_out, b_out), "non-zero offset rejected");
    CHECK(!dsv41_native::unpack_modelslim_w4a8_matrix(repo, "layers.0.ffn.experts.0.w1", N / 2, K, w_out, s_out, b_out), "wrong shape rejected");
    CHECK(!dsv41_native::unpack_modelslim_w4a8_matrix(repo, "bad_sum_ovf", N, K, w_out, s_out, b_out), "scale_bias float sum overflow rejected");
    CHECK(!dsv41_native::unpack_modelslim_w4a8_matrix(repo, "bad_exp_ovf", N, K, w_out, s_out, b_out), "expected bias float overflow rejected");

    repo.close_all();
    ::unlink((dir + "/s0.safetensors").c_str());
    ::unlink((dir + "/quant_model_weights.safetensors.index.json").c_str());
    ::rmdir(dir.c_str());

    std::printf("host/test_dsv41_loader: ALL 13 CHECKS PASS\n");
    return 0;
}
