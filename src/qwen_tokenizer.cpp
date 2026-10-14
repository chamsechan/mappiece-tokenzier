#include "qwen_tokenizer.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace qwen {
namespace {
void require(bool ok) {
  if (!ok) throw std::runtime_error("invalid or unsupported Qwen tokenizer.compact");
}
bool scalar(uint32_t cp) { return cp <= 0x10ffff && !(cp >= 0xd800 && cp <= 0xdfff); }
void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) out.push_back(static_cast<char>(cp));
  else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 63)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
    out.push_back(static_cast<char>(0x80 | (cp & 63)));
  } else {
    out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 63)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
    out.push_back(static_cast<char>(0x80 | (cp & 63)));
  }
}
// On failure consume the maximal valid prefix of an ill-formed sequence, as
// Rust String::from_utf8_lossy does. The offending next byte is processed again.
bool read_utf8(std::string_view s, size_t& pos, uint32_t& cp) {
  unsigned char b = s[pos++];
  if (b < 0x80) { cp = b; return true; }
  int n = b >= 0xc2 && b <= 0xdf ? 1 : b >= 0xe0 && b <= 0xef ? 2 : b >= 0xf0 && b <= 0xf4 ? 3 : 0;
  if (!n) return false;
  cp = b & (n == 1 ? 31 : n == 2 ? 15 : 7);
  for (int j = 0; j < n; ++j) {
    if (pos == s.size()) return false;
    unsigned char c = s[pos];
    if ((c & 0xc0) != 0x80 || (j == 0 &&
        ((b == 0xe0 && c < 0xa0) || (b == 0xed && c >= 0xa0) ||
         (b == 0xf0 && c < 0x90) || (b == 0xf4 && c >= 0x90)))) return false;
    ++pos;
    cp = (cp << 6) | (c & 63);
  }
  return true;
}
uint64_t pair_hash(uint32_t left, uint32_t right) {
  uint64_t x = (uint64_t(left) << 32) | right;
  x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
  return x ^ (x >> 31);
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
struct Mapping {
  void* data = MAP_FAILED;
  size_t size = 0;
  explicit Mapping(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open tokenizer.compact");
    struct stat st{};
    if (fstat(fd, &st) || st.st_size < 256 || st.st_size > 32*1024*1024) {
      close(fd); throw std::runtime_error("invalid Qwen tokenizer.compact size");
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
  uint32_t profile, base, count, merge_count, slot_count, added_count;
  uint32_t property_count, decomp_count, ccc_count, compose_count;
  const uint32_t *offsets, *merges, *slots, *byte_ids, *added, *properties, *decomp, *pool, *ccc, *compositions;
  const char* blob;
  std::array<uint32_t, 256> alphabet{};

  explicit Model(const std::string& dir) : mapping(dir + "/tokenizer.compact") {
    const uint32_t endian = 1;
    require(*reinterpret_cast<const unsigned char*>(&endian) == 1);
    const auto* data = static_cast<const unsigned char*>(mapping.data);
    std::array<uint32_t, 64> h{};
    std::memcpy(h.data(), data, 256);
    require(std::memcmp(data, "QWTOK\r\n\0", 8) == 0 && h[2] == 1 && h[3] == mapping.size);
    profile = h[5]; base = h[6]; count = h[7]; merge_count = h[8]; slot_count = h[9]; added_count = h[11];
    require((profile == 3 && base == 151643 && merge_count == 151387) ||
            (profile == 35 && base == 248044 && merge_count == 247587));
    require(count == base+26 && added_count == 26 && slot_count == 524288);
    property_count = h[12]; decomp_count = h[13]; ccc_count = h[15]; compose_count = h[16];
    require(property_count && property_count < 8192 && decomp_count < 4096 && h[14] < 16384 &&
            ccc_count < 4096 && compose_count < 4096);
    for (size_t i = 17; i < 24; ++i) require(h[i] == 0);
    for (size_t i = 35; i < h.size(); ++i) require(h[i] == 0);
    const size_t sizes[] = {size_t(count+1)*4, h[10], size_t(merge_count)*12, size_t(slot_count)*4, 256*4,
      size_t(added_count)*8, size_t(property_count)*12, size_t(decomp_count)*12, size_t(h[14])*4,
      size_t(ccc_count)*8, size_t(compose_count)*12};
    size_t end = 256;
    for (size_t i = 0; i < 11; ++i) {
      require(h[24+i] == ((end+3) & ~size_t{3}));
      require(h[24+i] <= mapping.size && sizes[i] <= mapping.size-h[24+i]);
      end = h[24+i]+sizes[i];
    }
    require(end == mapping.size && crc32(data+256, mapping.size-256) == h[4]);
    auto section = [&](int index) { return reinterpret_cast<const uint32_t*>(data+h[24+index]); };
    offsets=section(0); blob=reinterpret_cast<const char*>(data+h[25]); merges=section(2); slots=section(3);
    byte_ids=section(4); added=section(5); properties=section(6); decomp=section(7); pool=section(8);
    ccc=section(9); compositions=section(10);
    require(offsets[0] == 0 && offsets[count] == h[10]);
    for (uint32_t i = 0; i < count; ++i) require(offsets[i] < offsets[i+1] && offsets[i+1] <= h[10]);
    size_t occupied = 0;
    for (uint32_t i = 0; i < slot_count; ++i) { require(slots[i] <= merge_count); occupied += slots[i] != 0; }
    require(occupied == merge_count);
    for (uint32_t i = 0; i < merge_count; ++i) {
      auto p = merges+i*3;
      require(p[0] < base && p[1] < base && p[2] < base);
      auto a=raw(p[0]), b=raw(p[1]), joined=raw(p[2]);
      require(joined.size() == a.size()+b.size() && joined.substr(0,a.size()) == a && joined.substr(a.size()) == b);
      require(lookup(p[0],p[1]) == i);
    }
    uint32_t extra = 256;
    for (uint32_t b = 0; b < 256; ++b) {
      require(byte_ids[b] < base && raw(byte_ids[b]).size() == 1 && static_cast<unsigned char>(raw(byte_ids[b])[0]) == b);
      alphabet[b] = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : extra++;
    }
    for (uint32_t i = 0; i < added_count; ++i) {
      require(added[i*2] == base+i && added[i*2+1] <= 1);
      // All pinned added tokens are ASCII; their ByteLevel inverse is identity.
      for (unsigned char b : raw(base+i)) require(b >= 33 && b <= 126);
    }
    for (uint32_t i = 0; i < property_count; ++i) {
      auto p=properties+i*3;
      require(scalar(p[0]) && scalar(p[1]) && p[0] <= p[1] && p[2] && p[2] <= 15);
      if (i) require(p[-2] < p[0]);
    }
    for (uint32_t i = 0; i < decomp_count; ++i) {
      auto p=decomp+i*3;
      require(scalar(p[0]) && p[1] <= h[14] && p[2] && p[2] <= 4 && p[2] <= h[14]-p[1]);
      if (i) require(p[-3] < p[0]);
    }
    for (uint32_t i = 0; i < h[14]; ++i) require(scalar(pool[i]));
    for (uint32_t i = 0; i < ccc_count; ++i) {
      require(scalar(ccc[i*2]) && ccc[i*2+1] && ccc[i*2+1] <= 255);
      if (i) require(ccc[(i-1)*2] < ccc[i*2]);
    }
    for (uint32_t i = 0; i < compose_count; ++i) {
      auto p=compositions+i*3;
      require(scalar(p[0]) && scalar(p[1]) && scalar(p[2]));
      if (i) require(p[-3] < p[0] || (p[-3] == p[0] && p[-2] < p[1]));
    }
  }
  std::string_view raw(uint32_t id) const { return {blob+offsets[id], offsets[id+1]-offsets[id]}; }
  void check_id(int id) const { if (id < 0 || uint32_t(id) >= count) throw std::out_of_range("invalid token ID"); }
  uint32_t lookup(uint32_t a, uint32_t b) const {
    uint32_t pos=static_cast<uint32_t>(pair_hash(a,b)) & (slot_count-1);
    for (uint32_t n=0; n<slot_count; ++n, pos=(pos+1)&(slot_count-1)) {
      uint32_t rank=slots[pos];
      if (!rank) break;
      auto p=merges+(rank-1)*3;
      if (p[0] == a && p[1] == b) return rank-1;
    }
    return UINT32_MAX;
  }
  const uint32_t* find(const uint32_t* table, size_t n, size_t stride, uint32_t cp) const {
    size_t lo=0, hi=n;
    while (lo<hi) { size_t m=lo+(hi-lo)/2; if (table[m*stride]<cp) lo=m+1; else hi=m; }
    return lo<n && table[lo*stride] == cp ? table+lo*stride : nullptr;
  }
  uint32_t combining(uint32_t cp) const { auto p=find(ccc,ccc_count,2,cp); return p ? p[1] : 0; }
  uint32_t flags(uint32_t cp) const {
    size_t lo=0, hi=property_count;
    while (lo<hi) { size_t m=lo+(hi-lo)/2; if (properties[m*3+1]<cp) lo=m+1; else hi=m; }
    return lo<property_count && properties[lo*3]<=cp ? properties[lo*3+2] : 0;
  }
  uint32_t compose(uint32_t a, uint32_t b) const {
    if (a >= 0x1100 && a < 0x1113 && b >= 0x1161 && b < 0x1176)
      return 0xac00+((a-0x1100)*21+b-0x1161)*28;
    if (a >= 0xac00 && a < 0xd7a4 && (a-0xac00)%28 == 0 && b > 0x11a7 && b < 0x11c3)
      return a+b-0x11a7;
    size_t lo=0, hi=compose_count;
    while (lo<hi) {
      size_t m=lo+(hi-lo)/2; auto p=compositions+m*3;
      if (p[0]<a || (p[0]==a && p[1]<b)) lo=m+1; else hi=m;
    }
    auto p=compositions+lo*3;
    return lo<compose_count && p[0]==a && p[1]==b ? p[2] : 0;
  }
  std::vector<uint32_t> normalize(std::string_view text) const {
    std::vector<uint32_t> chars;
    chars.reserve(text.size());
    auto push=[&](uint32_t cp) {
      chars.push_back(cp);
      uint32_t cl=combining(cp);
      if (cl) {
        size_t j=chars.size()-1;
        while (j && combining(chars[j-1])>cl) { std::swap(chars[j],chars[j-1]); --j; }
      }
    };
    for (size_t pos=0; pos<text.size();) {
      uint32_t cp;
      if (!read_utf8(text,pos,cp)) throw std::invalid_argument("input is not valid UTF-8");
      if (cp >= 0xac00 && cp < 0xd7a4) {
        uint32_t s=cp-0xac00;
        push(0x1100+s/(21*28)); push(0x1161+(s/28)%21);
        if (s%28) push(0x11a7+s%28);
      } else if (auto p=find(decomp,decomp_count,3,cp)) {
        for (uint32_t j=0; j<p[2]; ++j) push(pool[p[1]+j]);
      } else push(cp);
    }
    if (chars.empty()) return chars;
    size_t written=1, starter=0;
    uint32_t previous=combining(chars[0]);
    for (size_t i=1; i<chars.size(); ++i) {
      uint32_t cp=chars[i], cl=combining(cp);
      uint32_t composite=(previous==0 || previous<cl) ? compose(chars[starter],cp) : 0;
      if (composite) chars[starter]=composite;
      else {
        if (cl==0) starter=written;
        chars[written++]=cp;
        previous=cl;
      }
    }
    chars.resize(written);
    return chars;
  }
  void bpe(std::string_view bytes, std::vector<int>& output) const {
    if (bytes.empty()) return;
    struct Symbol { uint32_t id; int prev, next; bool live; };
    struct Pair { uint32_t rank; int left, right; };
    struct Less { bool operator()(const Pair& a,const Pair& b) const {
      return a.rank>b.rank || (a.rank==b.rank && a.left>b.left);
    }};
    std::vector<Symbol> symbols;
    symbols.reserve(bytes.size());
    for (size_t i=0; i<bytes.size(); ++i) symbols.push_back({byte_ids[static_cast<unsigned char>(bytes[i])],int(i)-1,int(i)+1,true});
    symbols.back().next=-1;
    std::vector<Pair> heap;
    heap.reserve(bytes.size()*3);
    auto add=[&](int left, int right) {
      if (left<0 || right<0) return;
      uint32_t rank=lookup(symbols[left].id,symbols[right].id);
      if (rank!=UINT32_MAX) { heap.push_back({rank,left,right}); std::push_heap(heap.begin(),heap.end(),Less{}); }
    };
    for (size_t i=1; i<symbols.size(); ++i) add(int(i)-1,int(i));
    while (!heap.empty()) {
      std::pop_heap(heap.begin(),heap.end(),Less{});
      auto top=heap.back(); heap.pop_back();
      auto& left=symbols[top.left]; auto& right=symbols[top.right]; auto rule=merges+top.rank*3;
      if (!left.live || !right.live || left.next!=top.right || left.id!=rule[0] || right.id!=rule[1]) continue;
      left.id=rule[2]; left.next=right.next; right.live=false;
      if (left.next>=0) symbols[left.next].prev=top.left;
      add(left.prev,top.left); add(top.left,left.next);
    }
    for (int i=0; i>=0; i=symbols[i].next) output.push_back(static_cast<int>(symbols[i].id));
  }
  void ordinary(std::string_view text, std::vector<int>& output) const {
    auto chars=normalize(text);
    size_t n=chars.size();
    std::vector<uint32_t> f;
    f.reserve(n);
    for (auto cp:chars) f.push_back(flags(cp));
    const uint32_t word_mask=profile==35 ? 3 : 1;
    auto word=[&](size_t p) { return p<n && (f[p]&word_mask); };
    auto ws=[&](size_t p) { return p<n && (f[p]&8); };
    auto newline=[&](size_t p) { return p<n && (chars[p]==10 || chars[p]==13); };
    auto punct=[&](size_t p) { return p<n && !(f[p]&(word_mask|4|8)); };
    auto lower=[](uint32_t cp) { return cp>='A' && cp<='Z' ? cp+32 : cp==0x17f ? uint32_t('s') : cp; };
    for (size_t i=0; i<n;) {
      size_t end=i;
      // Alternatives follow the pinned regex order and greedy backtracking.
      if (chars[i]=='\'' && i+1<n) {
        auto a=lower(chars[i+1]);
        if (a=='s' || a=='t' || a=='m' || a=='d') end=i+2;
        else if (i+2<n && ((a=='r' && lower(chars[i+2])=='e') ||
                 (a=='v' && lower(chars[i+2])=='e') || (a=='l' && lower(chars[i+2])=='l'))) end=i+3;
      }
      if (end==i) {
        size_t start=i;
        if (!newline(i) && !(f[i]&(1|4))) ++start;
        if (!word(start)) start=i; // Backtrack the optional prefix.
        if (word(start)) { end=start+1; while (word(end)) ++end; }
      }
      if (end==i && (f[i]&4)) end=i+1;
      if (end==i) {
        size_t start=i+(chars[i]==' ');
        if (punct(start)) {
          end=start+1; while (punct(end)) ++end;
          while (newline(end)) ++end;
        }
      }
      if (end==i && ws(i)) {
        size_t stop=i, last_newline=i;
        while (ws(stop)) { if (newline(stop)) last_newline=stop+1; ++stop; }
        if (last_newline>i) end=last_newline;
        else if (stop==n) end=stop;
        else if (stop-i>=2) end=stop-1; // \s+(?!\S)
        else end=stop;
      }
      if (end==i) throw std::runtime_error("unhandled Qwen pre-tokenizer character");
      std::string bytes;
      for (size_t j=i; j<end; ++j) append_utf8(bytes,chars[j]);
      bpe(bytes,output);
      i=end;
    }
  }
};
Tokenizer::Tokenizer(const std::string& dir) : model_(std::make_shared<Model>(dir)) {}
const char* Tokenizer::model_name() const { return model_->profile==3 ? "qwen3-0.6b" : "qwen3.5-0.8b"; }
size_t Tokenizer::vocab_size() const { return model_->count; }
std::vector<int> Tokenizer::encode(std::string_view input) const {
  if (input.size()>256) throw std::invalid_argument("input exceeds 256 bytes");
  for (size_t pos=0; pos<input.size();) {
    uint32_t cp;
    if (!read_utf8(input,pos,cp)) throw std::invalid_argument("input is not valid UTF-8");
  }
  std::vector<int> ids;
  ids.reserve(input.size());
  size_t begin=0, i=0;
  while (i<input.size()) {
    uint32_t id=0; size_t length=0;
    if (input[i]=='<') for (uint32_t j=0; j<model_->added_count; ++j) {
      auto token=model_->raw(model_->base+j);
      if (token.size()>length && input.substr(i,token.size())==token) { length=token.size(); id=model_->base+j; }
    }
    if (length) {
      model_->ordinary(input.substr(begin,i-begin),ids);
      ids.push_back(static_cast<int>(id)); i+=length; begin=i;
    } else ++i;
  }
  model_->ordinary(input.substr(begin),ids);
  return ids;
}
std::string Tokenizer::piece(int id) const {
  model_->check_id(id);
  if (uint32_t(id)>=model_->base) return std::string(model_->raw(id));
  std::string out;
  for (unsigned char b:model_->raw(id)) append_utf8(out,model_->alphabet[b]);
  return out;
}
std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  std::string bytes;
  for (int id:ids) {
    model_->check_id(id);
    if (skip_special && uint32_t(id)>=model_->base && model_->added[(id-model_->base)*2+1]) continue;
    bytes.append(model_->raw(id));
  }
  std::string out;
  out.reserve(bytes.size());
  for (size_t pos=0; pos<bytes.size();) {
    size_t start=pos; uint32_t cp;
    if (read_utf8(bytes,pos,cp)) out.append(bytes,start,pos-start);
    else out.append("\xef\xbf\xbd",3);
  }
  return out;
}
}
