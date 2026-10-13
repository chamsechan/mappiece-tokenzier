#include "gemma_tokenizer.h"
#include <iostream>
#include <sstream>
int main(int argc,char** argv) {
  if (argc!=2) return 2;
  gemma::Tokenizer t(argv[1]);
  std::string line;
  while (std::getline(std::cin,line)) {
    try {
      std::string input;
      for (size_t i=1;i<line.size();i+=2) input+=static_cast<char>(std::stoi(line.substr(i,2),nullptr,16));
      auto ids=t.encode(input,line[0]=='1');
      std::cout<<"OK";
      for (int id:ids) std::cout<<' '<<id;
      std::cout<<'\n';
    } catch (const std::exception&) { std::cout<<"ERROR\n"; }
  }
}
