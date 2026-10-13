#include "reference_tokenizer.h"
#include <unistd.h>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

static long rss_kib() {
  std::ifstream f("/proc/self/statm");
  long total, resident;
  if (!(f >> total >> resident)) throw std::runtime_error("cannot read /proc/self/statm (Linux required)");
  return resident * sysconf(_SC_PAGESIZE) / 1024;
}
// /proc's VmHWM belongs to this executable's address space. getrusage's
// ru_maxrss may retain a large pre-exec launcher high-water mark on Linux.
static long peak_kib() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f,line)) {
    if (line.rfind("VmHWM:",0)==0) {
      std::istringstream values(line.substr(6)); long kib;
      if (values>>kib) return kib;
    }
  }
  throw std::runtime_error("cannot read VmHWM from /proc/self/status");
}
static std::string quote(const std::string& s) {
  std::string out="\"";
  const char* hex="0123456789abcdef";
  for (unsigned char c:s) {
    if (c=='"' || c=='\\') { out+='\\'; out+=c; }
    else if (c<32) { out+="\\u00"; out+=hex[c>>4]; out+=hex[c&15]; }
    else out+=c;
  }
  return out+'"';
}
static std::vector<int> parse_ids(std::string_view text) {
  std::vector<int> ids;
  auto whitespace = [](char c) { return c==' ' || c=='\t' || c=='\r' || c=='\n'; };
  size_t pos = 0;
  while (pos < text.size() && whitespace(text[pos])) ++pos;
  while (pos < text.size()) {
    int id = 0;
    auto parsed = std::from_chars(text.data()+pos, text.data()+text.size(), id);
    if (parsed.ec != std::errc{} || id < 0)
      throw std::invalid_argument("--decode expects nonnegative integer IDs separated by commas or whitespace");
    ids.push_back(id);
    pos = static_cast<size_t>(parsed.ptr-text.data());
    size_t end = pos;
    while (pos < text.size() && whitespace(text[pos])) ++pos;
    if (pos == text.size()) break;
    if (text[pos] == ',') {
      ++pos;
      while (pos < text.size() && whitespace(text[pos])) ++pos;
      if (pos == text.size()) throw std::invalid_argument("trailing comma in --decode IDs");
    } else if (pos == end) throw std::invalid_argument("invalid separator in --decode IDs");
  }
  return ids;
}
int main(int argc, char** argv) {
  try {
    std::string dir="models", input; bool bos=true, supplied=false;
    bool decoding=false, keep_special=false, native_decode=false;
    std::vector<int> decode_ids;
    int repeat=1;
    for (int i=1;i<argc;++i) {
      std::string arg=argv[i];
      auto value=[&]() -> std::string { if (++i>=argc) throw std::invalid_argument("missing value for "+arg); return argv[i]; };
      if (arg=="--model-dir") dir=value();
      else if (arg=="--text") { input=value(); supplied=true; }
      else if (arg=="--no-bos") bos=false;
      else if (arg=="--decode") {
        if (decoding) throw std::invalid_argument("--decode specified more than once");
        decoding=true;
        decode_ids=parse_ids(value());
      }
      else if (arg=="--keep-special-tokens") keep_special=true;
      else if (arg=="--native-decode") native_decode=true;
      else if (arg=="--repeat") {
        auto v=value(); size_t end=0; repeat=std::stoi(v,&end);
        if (end!=v.size() || repeat<1 || repeat>1000000) throw std::invalid_argument("repeat must be 1..1000000");
      }
      else if (arg=="--help") {
        std::cout<<"Usage: gemma-tokenize-reference [--model-dir models] [--text TEXT] [--no-bos] [--repeat N]\nWithout --text, reads up to 256 bytes from stdin until EOF, preserving newlines.\n";
        std::cout<<"Decode: gemma-tokenize-reference [--model-dir models] --decode '2,9259,236764,1902,236888' [--keep-special-tokens] [--repeat N]\nIDs may be comma- or whitespace-separated; --decode '' decodes an empty sequence.\n";
        std::cout<<"--native-decode selects direct SentencePiece Decode; requires --decode and excludes --keep-special-tokens.\n";
        return 0;
      } else throw std::invalid_argument("unknown argument: "+arg);
    }
    if (decoding && (supplied || !bos)) throw std::invalid_argument("--decode cannot be combined with --text or --no-bos");
    if (native_decode && (!decoding || keep_special)) throw std::invalid_argument("--native-decode requires --decode and excludes --keep-special-tokens");
    if (keep_special && !decoding) throw std::invalid_argument("--keep-special-tokens requires --decode");
    if (!supplied && !decoding) { char buffer[257]; std::cin.read(buffer,sizeof(buffer)); input.assign(buffer,static_cast<size_t>(std::cin.gcount())); }
    if (input.size()>256) throw std::invalid_argument("input exceeds 256 bytes");
    long before=rss_kib();
    auto start=std::chrono::steady_clock::now();
    gemma::reference::Tokenizer tokenizer(dir);
    double load_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    long loaded=rss_kib();
    if (decoding) {
      auto decode = [&] { return native_decode ? tokenizer.decode_native(decode_ids) : tokenizer.decode(decode_ids,!keep_special); };
      start=std::chrono::steady_clock::now();
      auto text=decode();
      double first_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
      long first=rss_kib();
      start=std::chrono::steady_clock::now();
      for (int i=0;i<repeat;++i) text=decode();
      double mean_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/repeat;
      long after=rss_kib(), peak=peak_kib();
      std::cout<<"{\n  \"skip_special_tokens\": "<<(native_decode?"null":(!keep_special?"true":"false"))
               <<",\n  \"decoder\": "<<quote(native_decode?"sentencepiece_native":"huggingface_compatible")
               <<",\n  \"token_count\": "<<decode_ids.size()<<",\n  \"text\": "<<quote(text)
               <<",\n  \"output_bytes\": "<<text.size()
               <<",\n  \"memory_kib\": {\"before_load\": "<<before<<", \"after_load\": "<<loaded
               <<", \"after_first_decode\": "<<first<<", \"after_repeated_decode\": "<<after<<", \"peak_rss\": "<<peak
               <<"},\n  \"timing\": {\"load_ms\": "<<load_ms<<", \"first_decode_us\": "<<first_us
               <<", \"repeat\": "<<repeat<<", \"mean_decode_us\": "<<mean_us<<"}\n}\n";
      return 0;
    }
    start=std::chrono::steady_clock::now();
    auto ids=tokenizer.encode(input,bos);
    double first_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    long first=rss_kib();
    start=std::chrono::steady_clock::now();
    for (int i=0;i<repeat;++i) ids=tokenizer.encode(input,bos);
    double mean_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/repeat;
    long after=rss_kib(), peak=peak_kib();
    std::cout<<"{\n  \"input_bytes\": "<<input.size()<<",\n  \"add_bos\": "<<(bos?"true":"false")<<",\n  \"token_count\": "<<ids.size()<<",\n  \"ids\": [";
    for (size_t i=0;i<ids.size();++i) std::cout<<(i?", ":"")<<ids[i];
    std::cout<<"],\n  \"tokens\": [";
    for (size_t i=0;i<ids.size();++i) std::cout<<(i?", ":"")<<quote(tokenizer.piece(ids[i]));
    std::cout<<"],\n  \"memory_kib\": {\"before_load\": "<<before<<", \"after_load\": "<<loaded<<", \"after_first_encode\": "<<first<<", \"after_repeated_encode\": "<<after<<", \"peak_rss\": "<<peak<<"},\n  \"timing\": {\"load_ms\": "<<load_ms<<", \"first_encode_us\": "<<first_us<<", \"repeat\": "<<repeat<<", \"mean_encode_us\": "<<mean_us<<"}\n}\n";
  } catch (const std::exception& e) { std::cerr<<"error: "<<e.what()<<'\n'; return 1; }
}
