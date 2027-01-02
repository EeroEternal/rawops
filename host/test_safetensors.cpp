// Repeatable host unit test for host/safetensors.hpp ModelSlim W8A8 & bounds validation.
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Ihost host/test_safetensors.cpp -o /var/tmp/test_safetensors && /var/tmp/test_safetensors

#include "safetensors.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

struct TensorBlob {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

template <typename T>
std::vector<uint8_t> to_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

bool write_test_repo(const std::string& dir, const std::vector<TensorBlob>& blobs) {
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

    std::ofstream sf(dir + "/shard0.safetensors", std::ios::binary);
    if (!sf) return false;
    uint64_t hlen = static_cast<uint64_t>(hdr.size());
    sf.write(reinterpret_cast<const char*>(&hlen), 8);
    sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& b : blobs) {
        if (!b.bytes.empty()) {
            sf.write(reinterpret_cast<const char*>(b.bytes.data()), static_cast<std::streamsize>(b.bytes.size()));
        }
    }
    sf.close();

    std::ofstream idx(dir + "/quant_model_weights.safetensors.index.json");
    if (!idx) return false;
    idx << "{\"weight_map\":{";
    for (size_t i = 0; i < blobs.size(); ++i) {
        if (i) idx << ",";
        idx << "\"" << blobs[i].name << "\":\"shard0.safetensors\"";
    }
    idx << "}}";
    return true;
}

#define CHECK(cond, msg)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);   \
            return 1;                                                      \
        }                                                                  \
    } while (0)

}  // namespace

int main() {
    char tmpl[] = "/var/tmp/rawops_st_test_XXXXXX";
    char* dir_c = ::mkdtemp(tmpl);
    CHECK(dir_c != nullptr, "mkdtemp");
    std::string dir(dir_c);

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

    std::vector<TensorBlob> blobs = {
        // 1. Valid ModelSlim I8 + F32 scale + F32 offset
        {"ok.weight", "I8", {2, 4}, to_bytes<int8_t>({10, -20, 30, -40, 50, -60, 70, -80})},
        {"ok.weight_scale", "F32", {2, 1}, to_bytes<float>({0.1f, 0.25f})},
        {"ok.weight_offset", "F32", {2, 1}, to_bytes<float>({2.0f, 0.0f})},

        // 2. Short scale (1 row instead of 2)
        {"short_sc.weight", "I8", {2, 4}, to_bytes<int8_t>({1, 2, 3, 4, 5, 6, 7, 8})},
        {"short_sc.weight_scale", "F32", {1, 1}, to_bytes<float>({0.5f})},

        // 3. Multi-column scale ([2, 2] instead of [2, 1])
        {"wide_sc.weight", "I8", {2, 4}, to_bytes<int8_t>({1, 2, 3, 4, 5, 6, 7, 8})},
        {"wide_sc.weight_scale", "F32", {2, 2}, to_bytes<float>({0.5f, 0.5f, 0.5f, 0.5f})},

        // 4. Non-finite scale
        {"nan_sc.weight", "I8", {2, 4}, to_bytes<int8_t>({1, 2, 3, 4, 5, 6, 7, 8})},
        {"nan_sc.weight_scale", "F32", {2, 1}, to_bytes<float>({0.5f, nan_f})},

        // 5. Present but invalid/unreadable offset (wrong dtype I32)
        {"bad_off_dt.weight", "I8", {2, 4}, to_bytes<int8_t>({1, 2, 3, 4, 5, 6, 7, 8})},
        {"bad_off_dt.weight_scale", "F32", {2, 1}, to_bytes<float>({0.5f, 0.5f})},
        {"bad_off_dt.weight_offset", "I32", {2, 1}, to_bytes<int32_t>({0, 0})},

        // 6. Present but non-finite offset
        {"inf_off.weight", "I8", {2, 4}, to_bytes<int8_t>({1, 2, 3, 4, 5, 6, 7, 8})},
        {"inf_off.weight_scale", "F32", {2, 1}, to_bytes<float>({0.5f, 0.5f})},
        {"inf_off.weight_offset", "F32", {2, 1}, to_bytes<float>({0.0f, inf_f})},

        // 7. Truncated tensor bytes (declares [2, 4] I8 = 8 bytes, only 4 bytes stored)
        {"trunc.weight", "I8", {2, 4}, to_bytes<int8_t>({1, 2, 3, 4})},
    };
    CHECK(write_test_repo(dir, blobs), "write_test_repo");

    st_loader::SafetensorsRepo repo;
    CHECK(repo.open(dir), "open quant_model_weights.safetensors.index.json");
    CHECK(repo.dtype_of("ok.weight") == "I8", "dtype_of I8");

    // Valid I8 2D read & row slice
    std::vector<int8_t> vi8;
    CHECK(repo.read_i8_2d("ok.weight", 2, 4, vi8) && vi8.size() == 8 && vi8[0] == 10 && vi8[7] == -80, "read_i8_2d");
    CHECK(!repo.read_i8_2d("ok.weight", 4, 2, vi8), "wrong shape rejected");
    CHECK(!repo.read_i8_slice0("ok.weight", 1, 2, vi8), "oob row slice rejected");
    CHECK(!repo.read_i8_slice0("ok.weight", -1, 1, vi8), "neg start rejected");
    CHECK(!repo.read_i8_slice0("trunc.weight", 0, 2, vi8), "truncated bytes rejected");

    // Valid ModelSlim BF16 row & column dequantization
    std::vector<uint16_t> vbf;
    CHECK(repo.read_bf16_slice0("ok.weight", 0, 2, vbf) && vbf.size() == 8, "read_bf16_slice0 valid I8");
    CHECK(std::fabs(st_loader::bf16_to_f32(vbf[0]) - 0.8f) < 1e-2f, "row0 col0 val");
    CHECK(std::fabs(st_loader::bf16_to_f32(vbf[7]) - (-20.0f)) < 1e-2f, "row1 col3 val");

    std::vector<uint16_t> vcol;
    int64_t out_rows = 0;
    CHECK(repo.read_bf16_col_slice("ok.weight", 2, 2, vcol, out_rows) && out_rows == 2 && vcol.size() == 4, "col slice valid");
    CHECK(std::fabs(st_loader::bf16_to_f32(vcol[0]) - 2.8f) < 2e-2f, "col slice val0");
    CHECK(std::fabs(st_loader::bf16_to_f32(vcol[3]) - (-20.0f)) < 1e-2f, "col slice val3");
    CHECK(!repo.read_bf16_col_slice("ok.weight", 3, 2, vcol, out_rows), "oob col slice rejected");
    CHECK(!repo.read_bf16_col_slice("ok.weight", -1, 1, vcol, out_rows), "neg col slice rejected");

    // Negative quantization metadata rejections
    CHECK(!repo.read_bf16_slice0("short_sc.weight", 0, 2, vbf), "short scale rejected (row)");
    CHECK(!repo.read_bf16_col_slice("short_sc.weight", 0, 2, vcol, out_rows), "short scale rejected (col)");
    CHECK(!repo.read_bf16_slice0("wide_sc.weight", 0, 2, vbf), "multi-col scale rejected");
    CHECK(!repo.read_bf16_slice0("nan_sc.weight", 0, 2, vbf), "NaN scale rejected");
    CHECK(!repo.read_bf16_slice0("bad_off_dt.weight", 0, 2, vbf), "unreadable offset rejected (row)");
    CHECK(!repo.read_bf16_col_slice("bad_off_dt.weight", 0, 2, vcol, out_rows), "unreadable offset rejected (col)");
    CHECK(!repo.read_bf16_slice0("inf_off.weight", 0, 2, vbf), "Inf offset rejected");

    std::vector<float> vf;
    CHECK(!repo.read_f32_slice0("ok.weight_scale", 0, 3, vf), "read_f32_slice0 oob rejected");
    CHECK(!repo.read_f32_per_row_slice("short_sc.weight_scale", 2, 0, 2, vf), "per_row short scale rejected");
    CHECK(!repo.read_f32_per_row_slice("nan_sc.weight_scale", 2, 0, 2, vf), "per_row NaN scale rejected");

    repo.close_all();

    // 8. Truncated physical shard file (valid header offsets [0, 8], only 4 payload bytes on disk)
    {
        std::string thdr = "{\"eof_trunc.weight\":{\"dtype\":\"I8\",\"shape\":[2,4],\"data_offsets\":[0,8]}}";
        std::ofstream tsf(dir + "/trunc_eof.safetensors", std::ios::binary);
        CHECK(static_cast<bool>(tsf), "open trunc_eof.safetensors");
        uint64_t thlen = static_cast<uint64_t>(thdr.size());
        tsf.write(reinterpret_cast<const char*>(&thlen), 8);
        tsf.write(thdr.data(), static_cast<std::streamsize>(thdr.size()));
        int8_t partial[4] = {1, 2, 3, 4};
        tsf.write(reinterpret_cast<const char*>(partial), 4);
        tsf.close();

        std::ofstream tidx(dir + "/quant_model_weights.safetensors.index.json");
        CHECK(static_cast<bool>(tidx), "overwrite index for trunc_eof");
        tidx << "{\"weight_map\":{\"eof_trunc.weight\":\"trunc_eof.safetensors\"}}";
        tidx.close();

        st_loader::SafetensorsRepo trepo;
        CHECK(trepo.open(dir), "open trunc_eof repo");
        CHECK(!trepo.read_i8_2d("eof_trunc.weight", 2, 4, vi8), "truncated file EOF rejected");
        trepo.close_all();
        ::unlink((dir + "/trunc_eof.safetensors").c_str());
    }

    ::unlink((dir + "/shard0.safetensors").c_str());
    ::unlink((dir + "/quant_model_weights.safetensors.index.json").c_str());
    ::rmdir(dir.c_str());

    std::printf("host/test_safetensors: ALL 23 CHECKS PASS\n");
    return 0;
}
