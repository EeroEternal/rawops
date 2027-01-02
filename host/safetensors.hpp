// Zero-dependency C++23 JSON parser + mmap Safetensors Multi-Shard Loader.
// Compiles cleanly with ftlc 0.5.10 (-std=c++23 -O3) and standard GCC/Clang.
// Designed for fast, low-RSS parallel 8-rank loading of Qwen3.8-Flash-Next (131 shards, ~335 GB).

#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace st_loader {

// ============================================================================
// Minimal zero-dependency JSON Value & Recursive-Descent Parser
// ============================================================================
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
    Type type = J_NULL;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const char* key) const {
        if (type != J_OBJ) return nullptr;
        auto it = obj.find(key);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    int64_t as_i64(int64_t def = 0) const {
        if (type == J_NUM) return i64;
        return def;
    }
    double as_f64(double def = 0.0) const {
        if (type == J_NUM) return num;
        return def;
    }
    const std::string& as_str() const { return str; }
};

struct JsonParser {
    const char* s = nullptr;
    size_t len = 0;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len) {
            unsigned char c = static_cast<unsigned char>(s[pos]);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
            else break;
        }
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= len || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < len) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= len) return false;
                char e = s[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (pos + 4 <= len) {
                            unsigned int code = 0;
                            for (int i = 0; i < 4; ++i) {
                                char h = s[pos++];
                                code <<= 4;
                                if (h >= '0' && h <= '9') code |= (h - '0');
                                else if (h >= 'a' && h <= 'f') code |= (h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') code |= (h - 'A' + 10);
                            }
                            if (code < 0x80) out.push_back(static_cast<char>(code));
                            else out.push_back('?');
                        }
                        break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JsonVal& v) {
        skip_ws();
        if (pos >= len) return false;
        char c = s[pos];
        if (c == '"') {
            v.type = JsonVal::J_STR;
            return parse_string(v.str);
        }
        if (c == '{') {
            v.type = JsonVal::J_OBJ;
            ++pos;
            skip_ws();
            if (pos < len && s[pos] == '}') { ++pos; return true; }
            while (pos < len) {
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= len || s[pos] != ':') return false;
                ++pos;
                JsonVal val;
                if (!parse_value(val)) return false;
                v.obj.emplace(std::move(k), std::move(val));
                skip_ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.type = JsonVal::J_ARR;
            ++pos;
            skip_ws();
            if (pos < len && s[pos] == ']') { ++pos; return true; }
            while (pos < len) {
                JsonVal elem;
                if (!parse_value(elem)) return false;
                v.arr.push_back(std::move(elem));
                skip_ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && pos + 4 <= len && std::memcmp(s + pos, "true", 4) == 0) {
            v.type = JsonVal::J_BOOL; v.b = true; pos += 4; return true;
        }
        if (c == 'f' && pos + 5 <= len && std::memcmp(s + pos, "false", 5) == 0) {
            v.type = JsonVal::J_BOOL; v.b = false; pos += 5; return true;
        }
        if (c == 'n' && pos + 4 <= len && std::memcmp(s + pos, "null", 4) == 0) {
            v.type = JsonVal::J_NULL; pos += 4; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = pos;
            if (s[pos] == '-') ++pos;
            bool is_float = false;
            while (pos < len && s[pos] >= '0' && s[pos] <= '9') ++pos;
            if (pos < len && s[pos] == '.') {
                is_float = true; ++pos;
                while (pos < len && s[pos] >= '0' && s[pos] <= '9') ++pos;
            }
            if (pos < len && (s[pos] == 'e' || s[pos] == 'E')) {
                is_float = true; ++pos;
                if (pos < len && (s[pos] == '+' || s[pos] == '-')) ++pos;
                while (pos < len && s[pos] >= '0' && s[pos] <= '9') ++pos;
            }
            std::string tok(s + start, pos - start);
            v.type = JsonVal::J_NUM;
            v.num = std::strtod(tok.c_str(), nullptr);
            v.i64 = is_float ? static_cast<int64_t>(v.num) : std::strtoll(tok.c_str(), nullptr, 10);
            return true;
        }
        return false;
    }
};

inline bool parse_json(const char* data, size_t len, JsonVal& out) {
    JsonParser p{data, len, 0};
    return p.parse_value(out);
}

inline bool parse_json_file(const std::string& path, JsonVal& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) { std::fclose(f); return false; }
    std::string buf(static_cast<size_t>(sz), '\0');
    size_t n = std::fread(buf.data(), 1, static_cast<size_t>(sz), f);
    std::fclose(f);
    return parse_json(buf.data(), n, out);
}

// ============================================================================
// BF16 <-> FP32 Host Conversion Helpers
// ============================================================================
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

// ============================================================================
// Safetensors Multi-Shard mmap Reader with Bounded Open-Shard LRU Cache
// ============================================================================
struct TensorMeta {
    std::string dtype;  // "BF16", "F32", "I64", "I8", etc.
    std::vector<int64_t> shape;
    uint64_t begin = 0; // byte offset relative to data_base
    uint64_t end   = 0;

    size_t elem_bytes() const {
        if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2;
        if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
        if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
        if (dtype == "I8" || dtype == "U8" || dtype == "BOOL") return 1;
        return 2;
    }
    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

struct MappedShard {
    std::string fname;
    int fd = -1;
    uint8_t* addr = nullptr;
    size_t file_size = 0;
    size_t data_base = 0;
    uint64_t last_use = 0;
    std::unordered_map<std::string, TensorMeta> tensors;

    void close() {
        if (addr && addr != MAP_FAILED) {
            ::madvise(addr, file_size, MADV_DONTNEED);
            ::munmap(addr, file_size);
        }
        if (fd >= 0) ::close(fd);
        addr = nullptr;
        fd = -1;
        file_size = 0;
        data_base = 0;
        tensors.clear();
    }
};

class SafetensorsRepo {
public:
    std::string model_dir;
    std::unordered_map<std::string, std::string> weight_map;
    std::unordered_map<std::string, MappedShard> shards;
    uint64_t use_clock = 0;
    size_t max_open_shards = 32;

    ~SafetensorsRepo() { close_all(); }

    bool open(const std::string& dir) {
        model_dir = dir;
        weight_map.clear();
        const char* idx_candidates[] = {
            "/model.safetensors.index.json",
            "/quant_model_weights.safetensors.index.json",
        };
        for (const char* cand : idx_candidates) {
            std::string idx_path = dir + cand;
            JsonVal idx;
            if (parse_json_file(idx_path, idx)) {
                const JsonVal* wm = idx.get("weight_map");
                if (!wm || wm->type != JsonVal::J_OBJ) return false;
                for (const auto& kv : wm->obj) {
                    weight_map.emplace(kv.first, kv.second.str);
                }
                if (!weight_map.empty()) return true;
            }
        }
        // Fallback: single model.safetensors or quant_model_weights.safetensors
        const char* single_candidates[] = {
            "model.safetensors",
            "quant_model_weights.safetensors",
        };
        for (const char* sf : single_candidates) {
            std::string single = dir + "/" + sf;
            if (::access(single.c_str(), R_OK) == 0) {
                MappedShard* ms = get_shard(sf);
                if (!ms) return false;
                for (const auto& kv : ms->tensors) {
                    weight_map.emplace(kv.first, sf);
                }
                if (!weight_map.empty()) return true;
            }
        }
        return false;
    }

    bool has(const std::string& key) const {
        return weight_map.find(key) != weight_map.end();
    }

    void close_all() {
        for (auto& kv : shards) kv.second.close();
        shards.clear();
    }

    MappedShard* get_shard(const std::string& fname) {
        auto it = shards.find(fname);
        if (it != shards.end()) {
            it->second.last_use = ++use_clock;
            return &it->second;
        }
        // Evict LRU shard if cache full (keeps RSS low across 8 parallel ranks)
        if (shards.size() >= max_open_shards) {
            auto victim = shards.begin();
            for (auto sit = shards.begin(); sit != shards.end(); ++sit) {
                if (sit->second.last_use < victim->second.last_use) victim = sit;
            }
            victim->second.close();
            shards.erase(victim);
        }
        std::string full_path = model_dir + "/" + fname;
        int fd = ::open(full_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            std::fprintf(stderr, "[safetensors] open failed: %s\n", full_path.c_str());
            return nullptr;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 16) {
            ::close(fd);
            return nullptr;
        }
        size_t fsz = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            std::perror("[safetensors] mmap failed");
            ::close(fd);
            return nullptr;
        }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, p, sizeof(hdr_len));
        if (hdr_len > fsz - 8) {
            ::munmap(p, fsz);
            ::close(fd);
            return nullptr;
        }
        JsonVal hdr;
        if (!parse_json(reinterpret_cast<const char*>(p) + 8, static_cast<size_t>(hdr_len), hdr) ||
            hdr.type != JsonVal::J_OBJ) {
            ::munmap(p, fsz);
            ::close(fd);
            return nullptr;
        }

        MappedShard ms;
        ms.fname = fname;
        ms.fd = fd;
        ms.addr = reinterpret_cast<uint8_t*>(p);
        ms.file_size = fsz;
        ms.data_base = 8 + static_cast<size_t>(hdr_len);
        ms.last_use = ++use_clock;

        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            if (kv.second.type != JsonVal::J_OBJ) continue;
            TensorMeta tm;
            if (const JsonVal* dt = kv.second.get("dtype")) tm.dtype = dt->str;
            if (const JsonVal* sh = kv.second.get("shape")) {
                for (const auto& d : sh->arr) tm.shape.push_back(d.as_i64());
            }
            if (const JsonVal* of = kv.second.get("data_offsets"); of && of->arr.size() == 2) {
                int64_t b = of->arr[0].as_i64(-1);
                int64_t e = of->arr[1].as_i64(-1);
                if (b < 0 || e < b) continue;
                tm.begin = static_cast<uint64_t>(b);
                tm.end   = static_cast<uint64_t>(e);
            } else {
                continue;
            }
            ms.tensors.emplace(kv.first, std::move(tm));
        }
        auto [ins_it, ok] = shards.emplace(fname, std::move(ms));
        return &ins_it->second;
    }

    bool lookup(const std::string& key, const uint8_t*& data_ptr, TensorMeta& meta) {
        auto it = weight_map.find(key);
        if (it == weight_map.end()) {
            std::fprintf(stderr, "[safetensors] missing key: %s\n", key.c_str());
            return false;
        }
        MappedShard* ms = get_shard(it->second);
        if (!ms) return false;
        auto tit = ms->tensors.find(key);
        if (tit == ms->tensors.end()) {
            std::fprintf(stderr, "[safetensors] key %s not in shard %s\n",
                         key.c_str(), it->second.c_str());
            return false;
        }
        meta = tit->second;
        uint64_t avail = static_cast<uint64_t>(ms->file_size - ms->data_base);
        if (meta.begin > meta.end || meta.end > avail) {
            std::fprintf(stderr, "[safetensors] truncated shard %s for key %s (offsets [%llu,%llu] > avail %llu)\n",
                         it->second.c_str(), key.c_str(),
                         static_cast<unsigned long long>(meta.begin),
                         static_cast<unsigned long long>(meta.end),
                         static_cast<unsigned long long>(avail));
            return false;
        }
        data_ptr = ms->addr + ms->data_base + meta.begin;
        return true;
    }

    static bool validate_slice0(const TensorMeta& tm, int64_t d0_start, int64_t d0_count,
                                size_t elem_bytes, int64_t& out_cnt, int64_t& out_stride0) {
        if (tm.shape.empty() || tm.end < tm.begin) return false;
        int64_t d0 = tm.shape[0];
        if (d0 < 0 || d0_start < 0 || d0_start > d0) return false;
        int64_t cnt = (d0_count < 0) ? (d0 - d0_start) : d0_count;
        if (cnt < 0 || cnt > d0 - d0_start) return false;
        int64_t stride0 = 1;
        for (size_t i = 1; i < tm.shape.size(); ++i) {
            if (tm.shape[i] < 0) return false;
            if (tm.shape[i] != 0 && stride0 > INT64_MAX / tm.shape[i]) return false;
            stride0 *= tm.shape[i];
        }
        if (d0 != 0 && stride0 > INT64_MAX / d0) return false;
        uint64_t total_elems = static_cast<uint64_t>(d0) * static_cast<uint64_t>(stride0);
        if (elem_bytes > 0 && total_elems > UINT64_MAX / elem_bytes) return false;
        if ((tm.end - tm.begin) < total_elems * elem_bytes) return false;
        out_cnt = cnt;
        out_stride0 = stride0;
        return true;
    }

    static bool is_per_row_1d(const TensorMeta& tm, int64_t exp_rows) {
        if (tm.shape.empty() || tm.shape[0] != exp_rows) return false;
        for (size_t i = 1; i < tm.shape.size(); ++i) {
            if (tm.shape[i] != 1) return false;
        }
        return true;
    }

    std::string dtype_of(const std::string& key) {
        const uint8_t* ptr = nullptr;
        TensorMeta tm;
        if (!lookup(key, ptr, tm)) return "";
        return tm.dtype;
    }

    // Read per-row FP32 vector (shape [N] or [N, 1], finite values) for slice [d0_start, d0_start+cnt)
    bool read_f32_per_row_slice(const std::string& key, int64_t exp_total_rows,
                                int64_t d0_start, int64_t d0_count,
                                std::vector<float>& dst) {
        const uint8_t* ptr = nullptr;
        TensorMeta tm;
        if (!lookup(key, ptr, tm)) return false;
        if (!is_per_row_1d(tm, exp_total_rows)) return false;
        if (!read_f32_slice0(key, d0_start, d0_count, dst)) return false;
        for (float v : dst) {
            if (!std::isfinite(v)) return false;
        }
        return true;
    }

    // Read exact 2D [exp_rows, exp_cols] INT8 tensor
    bool read_i8_2d(const std::string& key, int64_t exp_rows, int64_t exp_cols,
                    std::vector<int8_t>& dst) {
        const uint8_t* ptr = nullptr;
        TensorMeta tm;
        if (!lookup(key, ptr, tm) || tm.dtype != "I8") return false;
        if (tm.shape.size() != 2 || tm.shape[0] != exp_rows || tm.shape[1] != exp_cols) return false;
        return read_i8_slice0(key, 0, exp_rows, dst);
    }

    // Read full tensor or dim-0 slice [d0_start, d0_start + d0_count) as INT8 into dst
    bool read_i8_slice0(const std::string& key, int64_t d0_start, int64_t d0_count,
                        std::vector<int8_t>& dst) {
        const uint8_t* ptr = nullptr;
        TensorMeta tm;
        if (!lookup(key, ptr, tm) || tm.dtype != "I8") return false;
        int64_t cnt = 0, stride0 = 0;
        if (!validate_slice0(tm, d0_start, d0_count, 1, cnt, stride0)) return false;
        int64_t n_elems = cnt * stride0;
        dst.resize(static_cast<size_t>(n_elems));
        if (n_elems > 0) {
            std::memcpy(dst.data(), ptr + static_cast<size_t>(d0_start * stride0),
                        static_cast<size_t>(n_elems));
        }
        return true;
    }

    // Read full tensor or dim-0 slice [d0_start, d0_start + d0_count) as BF16 into dst
    bool read_bf16_slice0(const std::string& key, int64_t d0_start, int64_t d0_count,
                          std::vector<uint16_t>& dst) {
        const uint8_t* ptr = nullptr;
        TensorMeta tm;
        if (!lookup(key, ptr, tm)) return false;
        size_t eb = (tm.dtype == "BF16") ? 2 : (tm.dtype == "F32" ? 4 : (tm.dtype == "I8" ? 1 : 0));
        if (eb == 0) {
            std::fprintf(stderr, "[safetensors] unsupported dtype %s for %s\n",
                         tm.dtype.c_str(), key.c_str());
            return false;
        }
        int64_t cnt = 0, stride0 = 0;
        if (!validate_slice0(tm, d0_start, d0_count, eb, cnt, stride0)) return false;
        int64_t n_elems = cnt * stride0;
        dst.resize(static_cast<size_t>(n_elems));
        if (tm.dtype == "BF16") {
            if (n_elems > 0) {
                std::memcpy(dst.data(), ptr + static_cast<size_t>(d0_start * stride0) * 2,
                            static_cast<size_t>(n_elems) * 2);
            }
            return true;
        }
        if (tm.dtype == "F32") {
            const float* fp = reinterpret_cast<const float*>(ptr) + d0_start * stride0;
            for (int64_t i = 0; i < n_elems; ++i) dst[i] = f32_to_bf16_rne(fp[i]);
            return true;
        }
        if (tm.dtype == "I8" && has(key + "_scale")) {
            std::vector<int8_t> raw_i8(static_cast<size_t>(n_elems));
            if (n_elems > 0) {
                std::memcpy(raw_i8.data(), ptr + static_cast<size_t>(d0_start * stride0),
                            static_cast<size_t>(n_elems));
            }
            std::vector<float> sc, off;
            if (!read_f32_per_row_slice(key + "_scale", tm.shape[0], d0_start, cnt, sc) ||
                static_cast<int64_t>(sc.size()) != cnt) return false;
            bool has_off = has(key + "_offset");
            if (has_off) {
                if (!read_f32_per_row_slice(key + "_offset", tm.shape[0], d0_start, cnt, off) ||
                    static_cast<int64_t>(off.size()) != cnt) return false;
            }
            for (int64_t r = 0; r < cnt; ++r) {
                float s = sc[static_cast<size_t>(r)];
                float z = has_off ? off[static_cast<size_t>(r)] : 0.0f;
                const int8_t* src_r = raw_i8.data() + static_cast<size_t>(r * stride0);
                uint16_t* dst_r = dst.data() + static_cast<size_t>(r * stride0);
                for (int64_t c = 0; c < stride0; ++c) {
                    dst_r[c] = f32_to_bf16_rne((static_cast<float>(src_r[c]) - z) * s);
                }
            }
            return true;
        }
        std::fprintf(stderr, "[safetensors] unsupported dtype %s for %s\n",
                     tm.dtype.c_str(), key.c_str());
        return false;
    }

    // Read 2D [N, K] tensor column slice [:, col_start : col_start + col_count] as BF16
    bool read_bf16_col_slice(const std::string& key, int64_t col_start, int64_t col_count,
                             std::vector<uint16_t>& dst, int64_t& out_rows) {
        const uint8_t* ptr = nullptr;
        TensorMeta tm;
        if (!lookup(key, ptr, tm)) return false;
        if (tm.shape.size() != 2 || tm.end < tm.begin) return false;
        int64_t N = tm.shape[0];
        int64_t K = tm.shape[1];
        if (N < 0 || K < 0 || col_start < 0 || col_count < 0 || col_start > K || col_count > K - col_start) {
            return false;
        }
        size_t eb = (tm.dtype == "BF16") ? 2 : (tm.dtype == "F32" ? 4 : (tm.dtype == "I8" ? 1 : 0));
        if (eb == 0) return false;
        if (N != 0 && static_cast<uint64_t>(K) > UINT64_MAX / static_cast<uint64_t>(N)) return false;
        uint64_t total_elems = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
        if (total_elems > UINT64_MAX / eb || (tm.end - tm.begin) < total_elems * eb) return false;
        out_rows = N;
        dst.resize(static_cast<size_t>(N * col_count));
        if (tm.dtype == "BF16") {
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(ptr);
            for (int64_t r = 0; r < N; ++r) {
                if (col_count > 0) {
                    std::memcpy(dst.data() + r * col_count, sp + r * K + col_start,
                                static_cast<size_t>(col_count) * 2);
                }
            }
            return true;
        }
        if (tm.dtype == "F32") {
            const float* sp = reinterpret_cast<const float*>(ptr);
            for (int64_t r = 0; r < N; ++r) {
                for (int64_t c = 0; c < col_count; ++c) {
                    dst[r * col_count + c] = f32_to_bf16_rne(sp[r * K + col_start + c]);
                }
            }
            return true;
        }
        if (tm.dtype == "I8" && has(key + "_scale")) {
            std::vector<int8_t> raw_slice(static_cast<size_t>(N * col_count));
            const int8_t* sp = reinterpret_cast<const int8_t*>(ptr);
            for (int64_t r = 0; r < N; ++r) {
                if (col_count > 0) {
                    std::memcpy(raw_slice.data() + r * col_count, sp + r * K + col_start,
                                static_cast<size_t>(col_count));
                }
            }
            std::vector<float> sc, off;
            if (!read_f32_per_row_slice(key + "_scale", N, 0, N, sc) ||
                static_cast<int64_t>(sc.size()) != N) return false;
            bool has_off = has(key + "_offset");
            if (has_off) {
                if (!read_f32_per_row_slice(key + "_offset", N, 0, N, off) ||
                    static_cast<int64_t>(off.size()) != N) return false;
            }
            for (int64_t r = 0; r < N; ++r) {
                float s = sc[static_cast<size_t>(r)];
                float z = has_off ? off[static_cast<size_t>(r)] : 0.0f;
                const int8_t* sr = raw_slice.data() + static_cast<size_t>(r * col_count);
                uint16_t* dr = dst.data() + static_cast<size_t>(r * col_count);
                for (int64_t c = 0; c < col_count; ++c) {
                    dr[c] = f32_to_bf16_rne((static_cast<float>(sr[c]) - z) * s);
                }
            }
            return true;
        }
        return false;
    }

    bool read_f32_slice0(const std::string& key, int64_t d0_start, int64_t d0_count,
                         std::vector<float>& dst) {
        const uint8_t* ptr = nullptr;
        TensorMeta tm;
        if (!lookup(key, ptr, tm)) return false;
        size_t eb = (tm.dtype == "F32") ? 4 : (tm.dtype == "BF16" ? 2 : 0);
        if (eb == 0) return false;
        int64_t cnt = 0, stride0 = 0;
        if (!validate_slice0(tm, d0_start, d0_count, eb, cnt, stride0)) return false;
        int64_t n_elems = cnt * stride0;
        dst.resize(static_cast<size_t>(n_elems));
        if (tm.dtype == "F32") {
            if (n_elems > 0) {
                std::memcpy(dst.data(), ptr + static_cast<size_t>(d0_start * stride0) * 4,
                            static_cast<size_t>(n_elems) * 4);
            }
            return true;
        }
        if (tm.dtype == "BF16") {
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(ptr) + d0_start * stride0;
            for (int64_t i = 0; i < n_elems; ++i) dst[i] = bf16_to_f32(bp[i]);
            return true;
        }
        return false;
    }

    bool read_i64(const std::string& key, std::vector<int64_t>& dst) {
        const uint8_t* ptr = nullptr;
        TensorMeta tm;
        if (!lookup(key, ptr, tm)) return false;
        int64_t n = tm.numel();
        dst.resize(static_cast<size_t>(n));
        if (tm.dtype == "I64") {
            std::memcpy(dst.data(), ptr, static_cast<size_t>(n) * 8);
            return true;
        }
        if (tm.dtype == "I32") {
            const int32_t* ip = reinterpret_cast<const int32_t*>(ptr);
            for (int64_t i = 0; i < n; ++i) dst[i] = ip[i];
            return true;
        }
        return false;
    }

    int64_t dim0(const std::string& key) {
        const uint8_t* ptr = nullptr;
        TensorMeta tm;
        if (!lookup(key, ptr, tm) || tm.shape.empty()) return -1;
        return tm.shape[0];
    }
};

}  // namespace st_loader
