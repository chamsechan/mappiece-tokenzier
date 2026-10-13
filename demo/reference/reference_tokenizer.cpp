#include "reference_tokenizer.h"
#include <fstream>
#include <stdexcept>

namespace gemma::reference {
namespace {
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
int nibble(char c) {
  if (c >= '0' && c <= '9') return c-'0';
  if (c >= 'a' && c <= 'f') return c-'a'+10;
  throw std::runtime_error("invalid added_tokens.hex");
}
}
Tokenizer::Tokenizer(const std::string& dir) {
  const auto status = sp_.Load(dir + "/tokenizer.model");
  if (!status.ok()) throw std::runtime_error(status.ToString());
  if (sp_.bos_id() != 2 || sp_.GetPieceSize() != 262144)
    throw std::runtime_error("expected Gemma 3 tokenizer.model (262144 pieces, BOS=2)");
  std::ifstream f(dir + "/added_tokens.hex");
  if (!f) throw std::runtime_error("cannot open added_tokens.hex; run scripts/prepare_models.py");
  int id; std::string hex;
  while (f >> id >> hex) {
    if (id < 0 || hex.empty() || hex.size()%2) throw std::runtime_error("invalid added token");
    std::string token;
    for (size_t i=0;i<hex.size();i+=2) token += static_cast<char>((nibble(hex[i])<<4)|nibble(hex[i+1]));
    if (!added_.emplace(id, token).second) throw std::runtime_error("duplicate added token ID");
    if (id < sp_.GetPieceSize() && sp_.IdToPiece(id) != token)
      throw std::runtime_error("added token does not match SentencePiece vocabulary");
    size_t node=0;
    for (unsigned char c : token) {
      auto it=trie_[node].next.find(c);
      if (it == trie_[node].next.end()) {
        size_t next=trie_.size();
        trie_[node].next.emplace(c,next);
        trie_.emplace_back(); node=next;
      } else node=it->second;
    }
    if (trie_[node].id != -1) throw std::runtime_error("duplicate added token text");
    trie_[node].id=id;
  }
  if (!f.eof() || added_.size() != 6415) throw std::runtime_error("incomplete added_tokens.hex");
}
std::vector<int> Tokenizer::encode(std::string_view input, bool add_bos) const {
  if (input.size()>256) throw std::invalid_argument("input exceeds 256 bytes");
  check_utf8(input);
  std::vector<int> ids;
  ids.reserve(input.size()+1);
  if (add_bos) ids.push_back(sp_.bos_id());
  auto ordinary = [&](size_t begin, size_t end) {
    if (begin==end) return;
    std::vector<int> part;
    auto status=sp_.Encode(std::string(input.substr(begin,end-begin)), &part);
    if (!status.ok()) throw std::runtime_error(status.ToString());
    ids.insert(ids.end(),part.begin(),part.end());
  };
  size_t begin=0, i=0;
  while (i<input.size()) {
    size_t node=0, end=i; int id=-1;
    for (size_t j=i;j<input.size();++j) {
      auto it=trie_[node].next.find(static_cast<unsigned char>(input[j]));
      if (it==trie_[node].next.end()) break;
      node=it->second;
      if (trie_[node].id>=0) { id=trie_[node].id; end=j+1; }
    }
    if (id>=0) { ordinary(begin,i); ids.push_back(id); i=end; begin=i; }
    else ++i;
  }
  ordinary(begin,input.size());
  return ids;
}
std::string Tokenizer::piece(int id) const {
  auto it=added_.find(id);
  if (it!=added_.end()) return it->second;
  if (id<0 || id>=sp_.GetPieceSize()) throw std::out_of_range("invalid token ID");
  return sp_.IdToPiece(id);
}
std::string Tokenizer::decode_native(const std::vector<int>& ids) const {
  std::string text;
  const auto status=sp_.Decode(ids, &text);
  if (!status.ok()) throw std::runtime_error(status.ToString());
  return text;
}
std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special_tokens) const {
  // The original project had encode()/piece() only. This independent adapter
  // adds the pinned HF decoder semantics to the original SentencePiece storage.
  // It deliberately shares no implementation or model data with the compact path.
  auto special = [](int id) {
    switch (id) {
      case 0: case 1: case 2: case 3: case 4: case 105: case 106:
      case 255999: case 256000: case 262144: return true;
      default: return false;
    }
  };
  std::vector<std::string> pieces;
  pieces.reserve(ids.size());
  for (int id : ids) {
    auto token=piece(id);  // Also validates IDs, even when skipping specials.
    if (skip_special_tokens && special(id)) continue;
    size_t pos=0;
    while ((pos=token.find("\xe2\x96\x81",pos))!=std::string::npos) {
      token.replace(pos,3," ");
      ++pos;
    }
    pieces.push_back(std::move(token));
  }
  std::string text, bytes;
  auto flush = [&] {
    bool valid=true;
    try { check_utf8(bytes); }
    catch (const std::invalid_argument&) { valid=false; }
    if (valid) text+=bytes;
    else for (size_t i=0;i<bytes.size();++i) text+="\xef\xbf\xbd";
    bytes.clear();
  };
  for (const auto& token : pieces) {
    if (token.size()==6 && token.compare(0,3,"<0x")==0 && token.back()=='>') {
      bytes.push_back(static_cast<char>(std::stoi(token.substr(3,2),nullptr,16)));
    } else {
      flush();
      text+=token;
    }
  }
  flush();
  return text;
}
}
