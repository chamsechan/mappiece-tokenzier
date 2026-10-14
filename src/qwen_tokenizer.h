#pragma once
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace qwen {
// Internal backend. Public callers use compact::Tokenizer (or gemma::Tokenizer).
class Tokenizer {
 public:
  explicit Tokenizer(const std::string& directory);
  std::vector<int> encode(std::string_view input) const;
  std::string decode(const std::vector<int>& ids, bool skip_special) const;
  std::string piece(int id) const;
  const char* model_name() const;
  size_t vocab_size() const;
 private:
  struct Model;
  std::shared_ptr<const Model> model_;
};
}
