#include "gemma_tokenizer.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

static long memory(const std::string& key) {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind(key+":", 0) == 0) {
      std::istringstream value(line.substr(key.size()+1));
      long kib = 0;
      if (value >> kib) return kib;
    }
  }
  throw std::runtime_error("cannot read memory counter");
}
int main(int argc, char** argv) {
  try {
    if (argc != 2) return 2;
    size_t bytes = 0, tokens = 0;
    long after_load = 0, after_sweep = 0, peak = 0;
    // Repeated construction/destruction also exercises mapping ownership.
    for (int round = 0; round < 3; ++round) {
      gemma::Tokenizer t(argv[1]);
      after_load = memory("VmRSS");
      for (int id = 0; id < static_cast<int>(t.vocab_size()); ++id) {
        auto piece = t.piece(id);
        bytes += piece.size();
        if (piece.size() <= 256) tokens += t.encode(piece, false).size();
        // Visit the decoder as well, including ByteLevel pieces that represent
        // incomplete UTF-8 byte sequences when decoded on their own.
        t.decode({id}, false);
      }
      after_sweep = memory("VmRSS");
      peak = std::max({peak, after_load, after_sweep, memory("VmHWM")});
    }
    std::cout << "{\"after_load_kib\":" << after_load
              << ",\"after_vocabulary_sweep_kib\":" << after_sweep
              << ",\"after_destroy_kib\":" << memory("VmRSS")
              << ",\"peak_rss_kib\":" << std::max(peak, memory("VmHWM"))
              << ",\"visited_piece_bytes\":" << bytes
              << ",\"encoded_tokens\":" << tokens << "}\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
