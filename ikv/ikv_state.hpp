#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ikv {

struct CellMeta {
    int32_t pos = 0;
    std::vector<int32_t> seq_ids;
};

struct LayerTensor {
    int32_t type = 0;
    uint64_t row_bytes = 0;
    std::vector<uint8_t> data; // cell_count * row_bytes
};

struct KvSection {
    uint32_t n_stream = 1;
    uint32_t cell_count = 0;
    std::vector<CellMeta> meta;
    uint32_t v_trans = 0;
    uint32_t n_layer = 0;
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;
    std::vector<LayerTensor> k_layers;
    std::vector<LayerTensor> v_layers;
};

struct RecrSection {
    uint32_t cell_count = 0;
    std::vector<CellMeta> meta;
    std::vector<uint8_t> data; // opaque recurrent tensors (v_trans=0, n_layer, etc.)
};

struct HybridIswaState {
    uint32_t io_magic = 0;
    int32_t header_seq_id = 0;
    KvSection base;
    KvSection swa;
    RecrSection recr;
};

class ByteReader {
public:
    ByteReader(const uint8_t * ptr, size_t size) : ptr_(ptr), size_(size), off_(0) {}

    template <typename T>
    T read() {
        if (off_ + sizeof(T) > size_) {
            throw std::runtime_error("Unexpected EOF in state buffer");
        }
        T val;
        std::memcpy(&val, ptr_ + off_, sizeof(T));
        off_ += sizeof(T);
        return val;
    }

    void read_bytes(uint8_t * dst, size_t n) {
        if (off_ + n > size_) {
            throw std::runtime_error("Unexpected EOF reading tensor bytes");
        }
        if (n > 0) {
            std::memcpy(dst, ptr_ + off_, n);
            off_ += n;
        }
    }

    std::vector<uint8_t> read_rest() {
        std::vector<uint8_t> out(size_ - off_);
        if (!out.empty()) {
            std::memcpy(out.data(), ptr_ + off_, out.size());
        }
        off_ = size_;
        return out;
    }

    size_t offset() const { return off_; }
    size_t remaining() const { return size_ - off_; }

private:
    const uint8_t * ptr_;
    size_t size_;
    size_t off_;
};

class ByteWriter {
public:
    void reserve(size_t n) { buf_.reserve(n); }

    template <typename T>
    void write(const T & val) {
        const auto * p = reinterpret_cast<const uint8_t *>(&val);
        buf_.insert(buf_.end(), p, p + sizeof(T));
    }

    void write_bytes(const uint8_t * src, size_t n) {
        if (n > 0) {
            buf_.insert(buf_.end(), src, src + n);
        }
    }

    std::vector<uint8_t> take() { return std::move(buf_); }

private:
    std::vector<uint8_t> buf_;
};

inline KvSection parse_kv_section(ByteReader & r) {
    KvSection kv;
    kv.n_stream = r.read<uint32_t>();
    if (kv.n_stream != 1) {
        throw std::runtime_error("Expected n_stream == 1, got " + std::to_string(kv.n_stream));
    }
    kv.cell_count = r.read<uint32_t>();
    if (kv.cell_count == 0) {
        return kv;
    }

    kv.meta.resize(kv.cell_count);
    for (uint32_t i = 0; i < kv.cell_count; ++i) {
        kv.meta[i].pos = r.read<int32_t>();
        uint32_t n_seq = r.read<uint32_t>();
        if (n_seq > 64) {
            throw std::runtime_error("Unreasonable n_seq_id in KV meta: " + std::to_string(n_seq));
        }
        kv.meta[i].seq_ids.resize(n_seq);
        for (uint32_t j = 0; j < n_seq; ++j) {
            kv.meta[i].seq_ids[j] = r.read<int32_t>();
        }
    }

    kv.v_trans = r.read<uint32_t>();
    if (kv.v_trans != 0) {
        throw std::runtime_error("Expected v_trans == 0 (enable flash_attn), got " + std::to_string(kv.v_trans));
    }
    kv.n_layer = r.read<uint32_t>();
    kv.n_rot_k = r.read<uint32_t>();
    kv.n_rot_v = r.read<uint32_t>();

    kv.k_layers.resize(kv.n_layer);
    for (uint32_t l = 0; l < kv.n_layer; ++l) {
        kv.k_layers[l].type = r.read<int32_t>();
        kv.k_layers[l].row_bytes = r.read<uint64_t>();
        size_t bytes = static_cast<size_t>(kv.cell_count) * kv.k_layers[l].row_bytes;
        kv.k_layers[l].data.resize(bytes);
        r.read_bytes(kv.k_layers[l].data.data(), bytes);
    }

    kv.v_layers.resize(kv.n_layer);
    for (uint32_t l = 0; l < kv.n_layer; ++l) {
        kv.v_layers[l].type = r.read<int32_t>();
        kv.v_layers[l].row_bytes = r.read<uint64_t>();
        size_t bytes = static_cast<size_t>(kv.cell_count) * kv.v_layers[l].row_bytes;
        kv.v_layers[l].data.resize(bytes);
        r.read_bytes(kv.v_layers[l].data.data(), bytes);
    }
    return kv;
}

inline void write_kv_section(ByteWriter & w, const KvSection & kv) {
    w.write(kv.n_stream);
    w.write(kv.cell_count);
    if (kv.cell_count == 0) {
        return;
    }

    for (const auto & m : kv.meta) {
        w.write(m.pos);
        uint32_t n_seq = static_cast<uint32_t>(m.seq_ids.size());
        w.write(n_seq);
        for (int32_t sid : m.seq_ids) {
            w.write(sid);
        }
    }

    w.write(kv.v_trans);
    w.write(kv.n_layer);
    w.write(kv.n_rot_k);
    w.write(kv.n_rot_v);

    for (const auto & kl : kv.k_layers) {
        w.write(kl.type);
        w.write(kl.row_bytes);
        w.write_bytes(kl.data.data(), kl.data.size());
    }
    for (const auto & vl : kv.v_layers) {
        w.write(vl.type);
        w.write(vl.row_bytes);
        w.write_bytes(vl.data.data(), vl.data.size());
    }
}

inline HybridIswaState parse_state(const std::vector<uint8_t> & blob) {
    ByteReader r(blob.data(), blob.size());
    HybridIswaState st;
    st.io_magic = r.read<uint32_t>();
    st.header_seq_id = r.read<int32_t>();
    st.base = parse_kv_section(r);
    st.swa  = parse_kv_section(r);

    st.recr.cell_count = r.read<uint32_t>();
    if (st.recr.cell_count > 0) {
        st.recr.meta.resize(st.recr.cell_count);
        for (uint32_t i = 0; i < st.recr.cell_count; ++i) {
            st.recr.meta[i].pos = r.read<int32_t>();
            uint32_t n_seq = r.read<uint32_t>();
            if (n_seq > 64) {
                throw std::runtime_error("Unreasonable n_seq_id in recr meta");
            }
            st.recr.meta[i].seq_ids.resize(n_seq);
            for (uint32_t j = 0; j < n_seq; ++j) {
                st.recr.meta[i].seq_ids[j] = r.read<int32_t>();
            }
        }
        st.recr.data = r.read_rest();
    }

    if (r.remaining() != 0) {
        throw std::runtime_error("Trailing bytes after HybridIswaState parse: " + std::to_string(r.remaining()));
    }
    return st;
}

inline size_t kv_section_serialized_size(const KvSection & kv) {
    size_t sz = sizeof(uint32_t) * 2; // n_stream, cell_count
    if (kv.cell_count == 0) {
        return sz;
    }
    for (const auto & m : kv.meta) {
        sz += sizeof(int32_t) + sizeof(uint32_t) + m.seq_ids.size() * sizeof(int32_t);
    }
    sz += sizeof(uint32_t) * 4; // v_trans, n_layer, n_rot_k, n_rot_v
    for (const auto & kl : kv.k_layers) {
        sz += sizeof(int32_t) + sizeof(uint64_t) + kl.data.size();
    }
    for (const auto & vl : kv.v_layers) {
        sz += sizeof(int32_t) + sizeof(uint64_t) + vl.data.size();
    }
    return sz;
}

inline size_t serialized_size(const HybridIswaState & st) {
    size_t sz = sizeof(uint32_t) + sizeof(int32_t); // io_magic, header_seq_id
    sz += kv_section_serialized_size(st.base);
    sz += kv_section_serialized_size(st.swa);
    sz += sizeof(uint32_t); // recr.cell_count
    if (st.recr.cell_count > 0) {
        for (const auto & m : st.recr.meta) {
            sz += sizeof(int32_t) + sizeof(uint32_t) + m.seq_ids.size() * sizeof(int32_t);
        }
        sz += st.recr.data.size();
    }
    return sz;
}

inline std::vector<uint8_t> serialize_state(const HybridIswaState & st) {
    ByteWriter w;
    w.reserve(serialized_size(st));
    w.write(st.io_magic);
    w.write(st.header_seq_id);
    write_kv_section(w, st.base);
    write_kv_section(w, st.swa);
    w.write(st.recr.cell_count);
    if (st.recr.cell_count > 0) {
        for (const auto & m : st.recr.meta) {
            w.write(m.pos);
            uint32_t n_seq = static_cast<uint32_t>(m.seq_ids.size());
            w.write(n_seq);
            for (int32_t sid : m.seq_ids) {
                w.write(sid);
            }
        }
        w.write_bytes(st.recr.data.data(), st.recr.data.size());
    }
    return w.take();
}

// Keep cells whose indices are in [keep_indices] and shift their pos by pos_delta.
inline KvSection filter_kv_rows(const KvSection & src, const std::vector<uint32_t> & keep_indices, int32_t pos_delta) {
    KvSection out;
    out.n_stream = src.n_stream;
    out.cell_count = static_cast<uint32_t>(keep_indices.size());
    if (out.cell_count == 0) {
        return out;
    }
    out.v_trans = src.v_trans;
    out.n_layer = src.n_layer;
    out.n_rot_k = src.n_rot_k;
    out.n_rot_v = src.n_rot_v;
    out.meta.reserve(out.cell_count);
    for (uint32_t idx : keep_indices) {
        CellMeta m = src.meta[idx];
        m.pos += pos_delta;
        out.meta.push_back(std::move(m));
    }

    auto copy_layers = [&](const std::vector<LayerTensor> & src_layers, std::vector<LayerTensor> & dst_layers) {
        dst_layers.resize(src_layers.size());
        for (size_t l = 0; l < src_layers.size(); ++l) {
            dst_layers[l].type = src_layers[l].type;
            dst_layers[l].row_bytes = src_layers[l].row_bytes;
            uint64_t rb = src_layers[l].row_bytes;
            dst_layers[l].data.resize(static_cast<size_t>(out.cell_count) * rb);
            for (size_t dst_i = 0; dst_i < keep_indices.size(); ++dst_i) {
                uint32_t src_i = keep_indices[dst_i];
                std::memcpy(
                    dst_layers[l].data.data() + dst_i * rb,
                    src_layers[l].data.data() + static_cast<size_t>(src_i) * rb,
                    rb);
            }
        }
    };
    copy_layers(src.k_layers, out.k_layers);
    copy_layers(src.v_layers, out.v_layers);
    return out;
}

// Strip the first k tokens (e.g., 8-token BOS sink prefix) and shift remaining positions by -k.
inline HybridIswaState strip_prefix(const HybridIswaState & src, int32_t k) {
    HybridIswaState out;
    out.io_magic = src.io_magic;
    out.header_seq_id = src.header_seq_id;

    std::vector<uint32_t> keep_base;
    for (uint32_t i = 0; i < src.base.cell_count; ++i) {
        if (src.base.meta[i].pos >= k) {
            keep_base.push_back(i);
        }
    }
    out.base = filter_kv_rows(src.base, keep_base, -k);

    std::vector<uint32_t> keep_swa;
    for (uint32_t i = 0; i < src.swa.cell_count; ++i) {
        if (src.swa.meta[i].pos >= k) {
            keep_swa.push_back(i);
        }
    }
    out.swa = filter_kv_rows(src.swa, keep_swa, -k);

    out.recr = src.recr;
    for (auto & m : out.recr.meta) {
        m.pos -= k;
    }
    return out;
}

// Concatenate two KvSections: A (unchanged pos) + B (pos += b_pos_delta).
inline KvSection concat_kv(const KvSection & a, const KvSection & b, int32_t b_pos_delta, uint32_t max_trailing = 0) {
    if (a.cell_count == 0 && b.cell_count == 0) {
        return KvSection{};
    }
    if (a.cell_count == 0) {
        if (max_trailing > 0 && b.cell_count > max_trailing) {
            std::vector<uint32_t> idx;
            for (uint32_t i = b.cell_count - max_trailing; i < b.cell_count; ++i) idx.push_back(i);
            return filter_kv_rows(b, idx, b_pos_delta);
        }
        std::vector<uint32_t> idx(b.cell_count);
        for (uint32_t i = 0; i < b.cell_count; ++i) idx[i] = i;
        return filter_kv_rows(b, idx, b_pos_delta);
    }
    if (b.cell_count == 0) {
        if (max_trailing > 0 && a.cell_count > max_trailing) {
            std::vector<uint32_t> idx;
            for (uint32_t i = a.cell_count - max_trailing; i < a.cell_count; ++i) idx.push_back(i);
            return filter_kv_rows(a, idx, 0);
        }
        return a;
    }

    if (a.n_layer != b.n_layer) {
        throw std::runtime_error("Layer count mismatch in concat_kv");
    }

    uint32_t total = a.cell_count + b.cell_count;
    uint32_t skip = (max_trailing > 0 && total > max_trailing) ? (total - max_trailing) : 0;
    uint32_t a_start = std::min(skip, a.cell_count);
    uint32_t a_keep = a.cell_count - a_start;
    uint32_t b_start = (skip > a.cell_count) ? (skip - a.cell_count) : 0;
    uint32_t b_keep = b.cell_count - b_start;

    KvSection out;
    out.n_stream = a.n_stream;
    out.cell_count = a_keep + b_keep;
    out.v_trans = a.v_trans;
    out.n_layer = a.n_layer;
    out.n_rot_k = a.n_rot_k;
    out.n_rot_v = a.n_rot_v;
    out.meta.reserve(out.cell_count);
    for (uint32_t i = a_start; i < a.cell_count; ++i) {
        out.meta.push_back(a.meta[i]);
    }
    for (uint32_t i = b_start; i < b.cell_count; ++i) {
        CellMeta m = b.meta[i];
        m.pos += b_pos_delta;
        out.meta.push_back(std::move(m));
    }

    auto concat_layers = [&](const std::vector<LayerTensor> & al, const std::vector<LayerTensor> & bl, std::vector<LayerTensor> & dl) {
        dl.resize(al.size());
        for (size_t l = 0; l < al.size(); ++l) {
            if (al[l].type != bl[l].type || al[l].row_bytes != bl[l].row_bytes) {
                throw std::runtime_error("Tensor type/row_bytes mismatch in concat_kv");
            }
            uint64_t rb = al[l].row_bytes;
            dl[l].type = al[l].type;
            dl[l].row_bytes = rb;
            dl[l].data.resize(static_cast<size_t>(out.cell_count) * rb);
            if (a_keep > 0) {
                std::memcpy(dl[l].data.data(), al[l].data.data() + a_start * rb, a_keep * rb);
            }
            if (b_keep > 0) {
                std::memcpy(dl[l].data.data() + a_keep * rb, bl[l].data.data() + b_start * rb, b_keep * rb);
            }
        }
    };
    concat_layers(a.k_layers, b.k_layers, out.k_layers);
    concat_layers(a.v_layers, b.v_layers, out.v_layers);
    return out;
}

// Stitch file_state B (length M) after prefix_state A (length P).
inline HybridIswaState stitch(const HybridIswaState & a, const HybridIswaState & b, uint32_t swa_window = 1024) {
    int32_t p_len = static_cast<int32_t>(a.base.cell_count);
    HybridIswaState out;
    out.io_magic = a.io_magic;
    out.header_seq_id = a.header_seq_id;
    out.base = concat_kv(a.base, b.base, p_len, 0);
    out.swa  = concat_kv(a.swa,  b.swa,  p_len, swa_window);
    out.recr = b.recr;
    for (auto & m : out.recr.meta) {
        m.pos += p_len;
    }
    return out;
}

// Slice an EOF tail [start_tok .. M-1] from file_state (zero prefill!).
inline HybridIswaState slice_eof(const HybridIswaState & src, uint32_t start_tok) {
    if (start_tok >= src.base.cell_count) {
        throw std::runtime_error("slice_eof start_tok out of range");
    }
    HybridIswaState out;
    out.io_magic = src.io_magic;
    out.header_seq_id = src.header_seq_id;
    int32_t delta = -static_cast<int32_t>(start_tok);

    std::vector<uint32_t> keep_base;
    for (uint32_t i = 0; i < src.base.cell_count; ++i) {
        if (src.base.meta[i].pos >= static_cast<int32_t>(start_tok)) {
            keep_base.push_back(i);
        }
    }
    out.base = filter_kv_rows(src.base, keep_base, delta);

    std::vector<uint32_t> keep_swa;
    for (uint32_t i = 0; i < src.swa.cell_count; ++i) {
        if (src.swa.meta[i].pos >= static_cast<int32_t>(start_tok)) {
            keep_swa.push_back(i);
        }
    }
    out.swa = filter_kv_rows(src.swa, keep_swa, delta);

    out.recr = src.recr;
    for (auto & m : out.recr.meta) {
        m.pos += delta;
    }
    return out;
}

// Slice [start_tok .. end_tok) of base KV only (for mid-file hybrid slicing: caller prefills trailing 1024 tokens).
inline KvSection slice_base_range(const HybridIswaState & src, uint32_t start_tok, uint32_t end_tok) {
    std::vector<uint32_t> keep;
    for (uint32_t i = 0; i < src.base.cell_count; ++i) {
        int32_t p = src.base.meta[i].pos;
        if (p >= static_cast<int32_t>(start_tok) && p < static_cast<int32_t>(end_tok)) {
            keep.push_back(i);
        }
    }
    return filter_kv_rows(src.base, keep, -static_cast<int32_t>(start_tok));
}

// On-disk .ikv cartridge container
struct Cartridge {
    uint64_t src_size = 0;
    uint64_t src_fnv1a = 0;
    std::vector<int32_t> tokens;
    std::vector<uint32_t> line_to_tok; // 1-based line i -> line_to_tok[i-1] (plus sentinel at end = tokens.size())
    HybridIswaState state;
};

inline uint64_t fnv1a_64(const std::string & s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

inline void save_cartridge(const std::string & path, const Cartridge & c) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open for writing: " + path);
    const char magic[4] = {'I', 'K', 'V', '1'};
    uint32_t version = 1;
    uint32_t n_tok = static_cast<uint32_t>(c.tokens.size());
    uint32_t n_lines = static_cast<uint32_t>(c.line_to_tok.size());
    std::vector<uint8_t> state_blob = serialize_state(c.state);
    uint64_t state_size = state_blob.size();

    f.write(magic, 4);
    f.write(reinterpret_cast<const char *>(&version), 4);
    f.write(reinterpret_cast<const char *>(&c.src_size), 8);
    f.write(reinterpret_cast<const char *>(&c.src_fnv1a), 8);
    f.write(reinterpret_cast<const char *>(&n_tok), 4);
    f.write(reinterpret_cast<const char *>(&n_lines), 4);
    f.write(reinterpret_cast<const char *>(&state_size), 8);
    if (n_tok > 0) f.write(reinterpret_cast<const char *>(c.tokens.data()), n_tok * sizeof(int32_t));
    if (n_lines > 0) f.write(reinterpret_cast<const char *>(c.line_to_tok.data()), n_lines * sizeof(uint32_t));
    if (state_size > 0) f.write(reinterpret_cast<const char *>(state_blob.data()), state_size);
}

inline Cartridge load_cartridge(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open .ikv: " + path);
    char magic[4] = {};
    f.read(magic, 4);
    if (std::memcmp(magic, "IKV1", 4) != 0) throw std::runtime_error("Invalid .ikv magic");
    uint32_t version = 0, n_tok = 0, n_lines = 0;
    uint64_t state_size = 0;
    Cartridge c;
    f.read(reinterpret_cast<char *>(&version), 4);
    f.read(reinterpret_cast<char *>(&c.src_size), 8);
    f.read(reinterpret_cast<char *>(&c.src_fnv1a), 8);
    f.read(reinterpret_cast<char *>(&n_tok), 4);
    f.read(reinterpret_cast<char *>(&n_lines), 4);
    f.read(reinterpret_cast<char *>(&state_size), 8);
    c.tokens.resize(n_tok);
    c.line_to_tok.resize(n_lines);
    if (n_tok > 0) f.read(reinterpret_cast<char *>(c.tokens.data()), n_tok * sizeof(int32_t));
    if (n_lines > 0) f.read(reinterpret_cast<char *>(c.line_to_tok.data()), n_lines * sizeof(uint32_t));
    std::vector<uint8_t> state_blob(state_size);
    if (state_size > 0) f.read(reinterpret_cast<char *>(state_blob.data()), state_size);
    if (!f) throw std::runtime_error("Truncated .ikv file: " + path);
    c.state = parse_state(state_blob);
    return c;
}

} // namespace ikv
