#pragma once
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace qwen { class Tokenizer; }
namespace gemma {
class Tokenizer {
 public:
  explicit Tokenizer(const std::string& model_dir);
  // Valid UTF-8, at most 256 bytes; embedded NULs are supported.
  // add_bos adds Gemma BOS only. Qwen's postprocessor adds no prefix, as in HF.
  std::vector<int> encode(std::string_view input, bool add_bos = true) const;
  // Decode a complete sequence; no 256-byte limit. Unknown IDs throw out_of_range.
  // Matches the pinned Hugging Face decoder, including malformed byte fallback.
  std::string decode(const std::vector<int>& ids, bool skip_special_tokens = true) const;
  std::string piece(int id) const;
  const char* model_name() const;
  size_t vocab_size() const;
 private:
  struct Model;
  std::shared_ptr<const Model> model_;
  std::shared_ptr<const qwen::Tokenizer> qwen_;
};
}
