#pragma once
#include <sentencepiece_processor.h>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace gemma::reference {
// Encode input is valid UTF-8, at most 256 bytes (excluding a terminating NUL).
// Length-aware string_view also supports embedded NULs.
class Tokenizer {
 public:
  explicit Tokenizer(const std::string& model_dir);
  std::vector<int> encode(std::string_view input, bool add_bos = true) const;
  // HF-compatible complete-sequence decode over the original SentencePiece vocabulary.
  std::string decode(const std::vector<int>& ids, bool skip_special_tokens = true) const;
  // Direct SentencePiece Decode: its native special-token and byte-error semantics.
  std::string decode_native(const std::vector<int>& ids) const;
  std::string piece(int id) const;
 private:
  struct Node { std::map<unsigned char, size_t> next; int id = -1; };
  sentencepiece::SentencePieceProcessor sp_;
  std::vector<Node> trie_{1};
  std::map<int, std::string> added_;
};
}
