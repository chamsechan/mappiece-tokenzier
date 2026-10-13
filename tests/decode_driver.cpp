#include "tokenizer_under_test.h"
#include <iostream>
#include <sstream>
#include <stdexcept>

// One request per line: "0 ID ID ..." keeps specials, "1 ID ID ..." skips them.
// Response is hex so NULs, newlines and UTF-8 replacement characters are lossless.
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    TestTokenizer tokenizer(argv[1]);
    std::string line;
    while (std::getline(std::cin, line)) {
      try {
        std::istringstream values(line);
        int skip = -1;
        if (!(values >> skip) || (skip != 0 && skip != 1))
          throw std::invalid_argument("invalid skip flag");
        std::vector<int> ids;
        int id;
        while (values >> id) ids.push_back(id);
        if (!values.eof()) throw std::invalid_argument("invalid IDs");
        auto text = tokenizer.decode(ids, skip != 0);
        constexpr char hex[] = "0123456789abcdef";
        std::cout << "TEXT ";
        for (unsigned char c : text) std::cout << hex[c >> 4] << hex[c & 15];
        std::cout << '\n';
      } catch (const std::exception&) { std::cout << "ERROR\n"; }
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
