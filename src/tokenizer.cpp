#include "gemma_tokenizer.h"
#include "qwen_tokenizer.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gemma {
namespace {
constexpr uint32_t kCount = 262145, kSlots = 524288;
constexpr size_t kHeader = 128;
// HF added_tokens.special for the SHA-256-pinned model, NOT all added tokens
// and NOT SentencePiece's CONTROL type. Also checked by the offline compiler.
bool is_special(int id) {
  switch (id) {
    case 0: case 1: case 2: case 3: case 4: case 105: case 106:
    case 255999: case 256000: case 262144: return true;
    default: return false;
  }
}
void check_utf8(std::string_view s) {
  for (size_t i = 0; i < s.size();) {
    unsigned char c = s[i++];
    if (c < 0x80) continue;
    int n; unsigned cp, min;
    if (c >= 0xc2 && c <= 0xdf) { n=1; cp=c&31; min=0x80; }
    else if (c >= 0xe0 && c <= 0xef) { n=2; cp=c&15; min=0x800; }
    else if (c >= 0xf0 && c <= 0xf4) { n=3; cp=c&7; min=0x10000; }
    else throw std::invalid_argument("input is not valid UTF-8");
    while (n--) {
      if (i == s.size() || (static_cast<unsigned char>(s[i]) & 0xc0) != 0x80)
        throw std::invalid_argument("input is not valid UTF-8");
      cp = (cp << 6) | (static_cast<unsigned char>(s[i++]) & 63);
    }
    if (cp < min || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
      throw std::invalid_argument("input is not valid UTF-8");
  }
}
uint64_t hash_piece(std::string_view s) {
  uint64_t h = UINT64_C(14695981039346656037);
  for (unsigned char c : s) h = (h ^ c) * UINT64_C(1099511628211);
  return h;
}
uint32_t crc32(const unsigned char* bytes, size_t size) {
  static const auto table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t v = i;
      for (int j = 0; j < 8; ++j) v = (v >> 1) ^ ((v & 1) ? 0xedb88320U : 0);
      t[i] = v;
    }
    return t;
  }();
  uint32_t c = ~uint32_t{0};
  for (size_t i = 0; i < size; ++i) c = table[(c ^ bytes[i]) & 255] ^ (c >> 8);
  return ~c;
}
// mmap owns the only runtime copy. Closing the fd does not unmap the data.
struct Mapping {
  void* data = MAP_FAILED;
  size_t size = 0;
  explicit Mapping(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open tokenizer.compact; run scripts/prepare_models.py");
    struct stat st{};
    if (fstat(fd, &st) || st.st_size < static_cast<off_t>(kHeader) || st.st_size > 16*1024*1024) {
      close(fd);
      throw std::runtime_error("invalid tokenizer.compact size");
    }
    size = static_cast<size_t>(st.st_size);
    data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED) throw std::runtime_error("cannot mmap tokenizer.compact");
  }
  ~Mapping() { if (data != MAP_FAILED) munmap(data, size); }
  Mapping(const Mapping&) = delete;
  Mapping& operator=(const Mapping&) = delete;
};
}

struct Tokenizer::Model {
  Mapping mapping;
  const uint32_t *offsets = nullptr, *scores = nullptr, *slots = nullptr;
  const uint32_t *nodes = nullptr, *edges = nullptr;
  const unsigned char* types = nullptr;
  const char* blob = nullptr;
  std::array<uint32_t, 256> root{};
  std::array<int, 256> byte_ids{};

  explicit Model(const std::string& dir) : mapping(dir + "/tokenizer.compact") {
    const uint32_t endian = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian) != 1)
      throw std::runtime_error("tokenizer.compact requires a little-endian host");
    const auto* data = static_cast<const unsigned char*>(mapping.data);
    std::array<uint32_t, 32> h{};
    std::memcpy(h.data(), data, kHeader);
    auto require = [](bool valid) {
      if (!valid) throw std::runtime_error("invalid or unsupported tokenizer.compact");
    };
    require(std::memcmp(data, "G3TOK\r\n\0", 8) == 0 && h[2] == 1 && h[3] == mapping.size);
    require(h[5] == 262144 && h[6] == kCount && h[7] == kSlots && h[18] == 2 && h[19] == 3);
    require(h[8] > 0 && h[8] <= 131072 && h[9] == h[8] - 1);
    for (size_t i = 20; i < h.size(); ++i) require(h[i] == 0);
    const size_t sizes[] = {(kCount+1)*4, kCount*4, kCount, kSlots*4,
                            size_t(h[8])*16, size_t(h[9])*8, h[17]};
    size_t end = kHeader;
    for (int i = 0; i < 7; ++i) {
      require(h[10+i] == ((end+3) & ~size_t{3}));
      require(h[10+i] <= mapping.size && sizes[i] <= mapping.size-h[10+i]);
      end = h[10+i] + sizes[i];
    }
    require(end == mapping.size && crc32(data+kHeader, mapping.size-kHeader) == h[4]);
    offsets = reinterpret_cast<const uint32_t*>(data+h[10]);
    scores = reinterpret_cast<const uint32_t*>(data+h[11]);
    types = data+h[12];
    slots = reinterpret_cast<const uint32_t*>(data+h[13]);
    nodes = reinterpret_cast<const uint32_t*>(data+h[14]);
    edges = reinterpret_cast<const uint32_t*>(data+h[15]);
    blob = reinterpret_cast<const char*>(data+h[16]);
    require(offsets[0] == 0 && offsets[kCount] == h[17]);
    byte_ids.fill(-1);
    size_t byte_count = 0;
    for (uint32_t i = 0; i < kCount; ++i) {
      require(offsets[i] < offsets[i+1] && offsets[i+1] <= h[17]);
      require(std::isfinite(score(i)));
      require(i == kCount-1 ? types[i] == 0 :
              (types[i] == 1 || types[i] == 2 || types[i] == 3 || types[i] == 4 || types[i] == 6));
      if (types[i] == 6) {
        auto p = piece(i);
        require(p.size() == 6 && p.substr(0,3) == "<0x" && p[5] == '>');
        auto hex = [&](char c) -> int {
          if (c >= '0' && c <= '9') return c-'0';
          require(c >= 'A' && c <= 'F');
          return c-'A'+10;
        };
        unsigned b = hex(p[3])*16 + hex(p[4]);
        require(byte_ids[b] == -1);
        byte_ids[b] = static_cast<int>(i);
        ++byte_count;
      }
    }
    require(byte_count == 256 && types[2] == 3 && types[3] == 2);
    require(piece(2) == "<bos>" && piece(3) == "<unk>" && piece(kCount-1) == "<image_soft_token>");
    size_t occupied = 0;
    for (uint32_t i = 0; i < kSlots; ++i) {
      require(slots[i] <= kCount);
      occupied += slots[i] != 0;
    }
    require(occupied == kCount);
    uint32_t edge_end = 0;
    for (uint32_t i = 0; i < h[8]; ++i) {
      const uint32_t* node = nodes + i*4;
      require(node[0] == edge_end && node[1] <= 256 && node[1] <= h[9]-edge_end);
      require(node[2] <= kCount && node[3] <= h[5]);
      if (node[3]) require(types[node[3]-1] == 4);
      for (uint32_t j = 0; j < node[1]; ++j) {
        const uint32_t* edge = edges + (node[0]+j)*2;
        require(edge[0] <= 255 && edge[1] > i && edge[1] < h[8]);
        if (j) require(edge[-2] < edge[0]);
        if (i == 0) root[edge[0]] = edge[1];
      }
      edge_end += node[1];
    }
    require(edge_end == h[9] && nodes[2] == 0 && nodes[3] == 0);
  }
  std::string_view piece(uint32_t id) const {
    return {blob+offsets[id], offsets[id+1]-offsets[id]};
  }
  float score(uint32_t id) const {
    float value;
    std::memcpy(&value, scores+id, sizeof(value));
    return value;
  }
  int lookup(std::string_view text) const {
    uint32_t pos = static_cast<uint32_t>(hash_piece(text)) & (kSlots-1);
    // Bounded even for a malformed index. The loaded table must contain empty slots.
    for (uint32_t probes = 0; probes < kSlots; ++probes, pos = (pos+1) & (kSlots-1)) {
      const uint32_t value = slots[pos];
      if (!value) return -1;
      if (piece(value-1) == text) return static_cast<int>(value-1);
    }
    return -1;
  }
  // Return the longest terminal, selecting raw added (2) or normalized user (3).
  int match(std::string_view text, size_t& length, unsigned terminal) const {
    if (text.empty()) return -1;
    uint32_t node = root[static_cast<unsigned char>(text[0])];
    int id = -1;
    for (size_t i = 1; node; ++i) {
      const uint32_t* n = nodes + node*4;
      if (n[terminal]) { id = static_cast<int>(n[terminal]-1); length = i; }
      if (i == text.size()) break;
      uint32_t low = n[0], high = n[0]+n[1];
      const uint32_t c = static_cast<unsigned char>(text[i]);
      while (low < high) {
        uint32_t mid = low+(high-low)/2;
        if (edges[mid*2] < c) low = mid+1;
        else high = mid;
      }
      node = low < n[0]+n[1] && edges[low*2] == c ? edges[low*2+1] : 0;
    }
    return id;
  }
  void encode_ordinary(std::string_view input, std::vector<int>& output) const {
    if (input.empty()) return;
    std::array<char, 768> normalized;
    size_t length = 0;
    for (char c : input) {
      if (c == ' ') {
        normalized[length++] = '\xe2'; normalized[length++] = '\x96'; normalized[length++] = '\x81';
      } else normalized[length++] = c;
    }
    struct Symbol { int prev, next; uint16_t start, size; int id; bool frozen; };
    struct Pair { int left, right, id; uint16_t size; float score; };
    struct Less {
      bool operator()(const Pair& a, const Pair& b) const {
        return a.score < b.score || (a.score == b.score && a.left > b.left);
      }
    };
    // Normalization changes bytes but not the number of Unicode characters.
    std::array<Symbol, 256> symbols;
    // Initial n-1 candidates plus at most 2 for each of n-1 merges.
    std::array<Pair, 768> heap;
    size_t count = 0, heap_size = 0;
    for (size_t pos = 0; pos < length;) {
      std::string_view rest(normalized.data()+pos, length-pos);
      size_t size = 0;
      int id = match(rest, size, 3);
      bool frozen = id >= 0;
      if (!frozen) {
        unsigned char c = static_cast<unsigned char>(rest[0]);
        size = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
        id = lookup(rest.substr(0, size));
      }
      symbols[count] = {static_cast<int>(count)-1, static_cast<int>(count)+1,
                        static_cast<uint16_t>(pos), static_cast<uint16_t>(size), id, frozen};
      ++count;
      pos += size;
    }
    symbols[count-1].next = -1;
    auto add_pair = [&](int left, int right) {
      if (left < 0 || right < 0 || symbols[left].frozen || symbols[right].frozen) return;
      const auto& a = symbols[left];
      size_t size = a.size + symbols[right].size;
      int id = lookup({normalized.data()+a.start, size});
      if (id < 0 || (types[id] != 1 && types[id] != 4)) return;
      heap[heap_size++] = {left, right, id, static_cast<uint16_t>(size), score(id)};
      std::push_heap(heap.begin(), heap.begin()+heap_size, Less{});
    };
    for (size_t i = 1; i < count; ++i) add_pair(static_cast<int>(i)-1, static_cast<int>(i));
    while (heap_size) {
      std::pop_heap(heap.begin(), heap.begin()+heap_size, Less{});
      Pair top = heap[--heap_size];
      auto& left = symbols[top.left];
      auto& right = symbols[top.right];
      if (!left.size || !right.size || left.next != top.right || left.size+right.size != top.size) continue;
      left.size = top.size;
      left.id = top.id;
      left.next = right.next;
      if (right.next >= 0) symbols[right.next].prev = top.left;
      right.size = 0;
      add_pair(left.prev, top.left);
      add_pair(top.left, left.next);
    }
    for (int i = 0; i >= 0; i = symbols[i].next) {
      const auto& s = symbols[i];
      if (s.id >= 0 && types[s.id] != 2) output.push_back(s.id);
      else for (size_t j = 0; j < s.size; ++j)
        output.push_back(byte_ids[static_cast<unsigned char>(normalized[s.start+j])]);
    }
  }
};

Tokenizer::Tokenizer(const std::string& dir) {
  std::ifstream file(dir + "/tokenizer.compact", std::ios::binary);
  char magic[8]{};
  file.read(magic, sizeof(magic));
  if (file.gcount() == 8 && std::memcmp(magic, "QWTOK\r\n\0", 8) == 0)
    qwen_ = std::make_shared<qwen::Tokenizer>(dir);
  else model_ = std::make_shared<Model>(dir);
}
const char* Tokenizer::model_name() const { return qwen_ ? qwen_->model_name() : "gemma3-270m"; }
size_t Tokenizer::vocab_size() const { return qwen_ ? qwen_->vocab_size() : kCount; }
std::vector<int> Tokenizer::encode(std::string_view input, bool add_bos) const {
  if (qwen_) return qwen_->encode(input);
  if (input.size() > 256) throw std::invalid_argument("input exceeds 256 bytes");
  check_utf8(input);
  std::vector<int> ids;
  ids.reserve(input.size()+1);
  if (add_bos) ids.push_back(2);
  size_t begin = 0, i = 0;
  while (i < input.size()) {
    size_t length = 0;
    int id = model_->match(input.substr(i), length, 2);
    if (id >= 0) {
      model_->encode_ordinary(input.substr(begin, i-begin), ids);
      ids.push_back(id);
      i += length;
      begin = i;
    } else ++i;
  }
  model_->encode_ordinary(input.substr(begin), ids);
  return ids;
}
std::string Tokenizer::piece(int id) const {
  if (qwen_) return qwen_->piece(id);
  if (id < 0 || id >= static_cast<int>(kCount)) throw std::out_of_range("invalid token ID");
  return std::string(model_->piece(static_cast<uint32_t>(id)));
}
std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special_tokens) const {
  if (qwen_) return qwen_->decode(ids, skip_special_tokens);
  std::string output;
  // Stage byte runs directly in the output; no second vocabulary or byte buffer.
  size_t byte_start = 0, byte_count = 0;
  auto flush_bytes = [&] {
    if (!byte_count) return;
    bool valid = true;
    try { check_utf8(std::string_view(output).substr(byte_start, byte_count)); }
    catch (const std::invalid_argument&) { valid = false; }
    // HF ByteFallback replaces EVERY byte in an invalid run, even valid prefixes.
    if (!valid) {
      output.resize(byte_start);
      for (size_t i = 0; i < byte_count; ++i) output.append("\xef\xbf\xbd", 3);
    }
    byte_count = 0;
  };
  for (int id : ids) {
    if (id < 0 || id >= static_cast<int>(kCount)) throw std::out_of_range("invalid token ID");
    // Skipped tokens must not split a byte run.
    if (skip_special_tokens && is_special(id)) continue;
    auto text = model_->piece(static_cast<uint32_t>(id));
    if (model_->types[id] == 6) {
      auto hex = [](char c) { return c <= '9' ? c-'0' : c-'A'+10; };
      if (!byte_count) byte_start = output.size();
      output.push_back(static_cast<char>(hex(text[3])*16 + hex(text[4])));
      ++byte_count;
    } else {
      flush_bytes();
      // Replace happens on token text BEFORE byte fallback, so a byte-encoded
      // U+2581 remains U+2581 rather than becoming an ASCII space.
      size_t begin = 0;
      for (size_t pos = text.find("\xe2\x96\x81"); pos != std::string_view::npos;
           pos = text.find("\xe2\x96\x81", begin)) {
        output.append(text.data()+begin, pos-begin);
        output.push_back(' ');
        begin = pos+3;
      }
      output.append(text.data()+begin, text.size()-begin);
    }
  }
  flush_bytes();
  return output;
}
}
