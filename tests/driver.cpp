#include "tokenizer_under_test.h"
#include <iostream>
#include <sstream>
int main(int argc,char** argv) {
  if (argc!=2) return 2;
  TestTokenizer t(argv[1]);
  std::string line;
  while (std::getline(std::cin,line)) {
    try {
      if (!line.empty() && line[0]=='P') {
        const auto piece=t.piece(std::stoi(line.substr(1)));
        static const char hex[]="0123456789abcdef";
        std::cout<<"PIECE ";
        for (unsigned char c:piece) std::cout<<hex[c>>4]<<hex[c&15];
        std::cout<<'\n';
        continue;
      }
      std::string input;
      for (size_t i=1;i<line.size();i+=2) input+=static_cast<char>(std::stoi(line.substr(i,2),nullptr,16));
      auto ids=t.encode(input,line[0]=='1');
      std::cout<<"OK";
      for (int id:ids) std::cout<<' '<<id;
      std::cout<<'\n';
    } catch (const std::exception&) { std::cout<<"ERROR\n"; }
  }
}
