#pragma once

// Protocol-2 container compatibility only. Tensor reconstruction and storage
// reading remain in LibTorch. Parse opcodes; never search/replace payload bytes.
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace terlan::checkpoint {
inline std::string normalize_ordered_dicts(const char* data, std::size_t size) {
  enum class Kind { Other, OrderedConstructor, EmptyTuple, Dict, String };
  struct Object {
    Kind kind = Kind::Other;
    std::string text;
    bool ordered = false;
    bool metadata_only = true;
    std::size_t entries = 0;
  };
  struct Value { std::shared_ptr<Object> object; std::size_t start; };
  std::vector<Value> stack;
  std::vector<std::size_t> marks;
  std::unordered_map<std::uint32_t, std::shared_ptr<Object>> memo;
  std::string out;
  std::size_t pos = 0;
  auto fail = []() { throw std::invalid_argument("unsupported or malformed checkpoint pickle (expected protocol-2 named tensor dictionary)"); };
  auto take = [&](std::size_t n) {
    if (n > size - pos) fail();
    const auto start = pos; pos += n; return start;
  };
  auto byte = [&]() { return static_cast<unsigned char>(data[take(1)]); };
  auto u32 = [&]() {
    const auto p = take(4); std::uint32_t n = 0;
    for (unsigned i = 0; i < 4; ++i) n |= std::uint32_t(static_cast<unsigned char>(data[p+i])) << (8*i);
    return n;
  };
  auto line = [&]() {
    const auto start = pos;
    while (pos < size && data[pos] != '\n') ++pos;
    if (pos == size) fail();
    return std::string(data + start, take(1) - start);
  };
  auto push = [&](Kind kind, std::size_t start) {
    auto object = std::make_shared<Object>(); object->kind = kind;
    stack.push_back({object, start});
  };
  auto require = [&](std::size_t n) { if (stack.size() < n) fail(); };
  auto mark = [&]() {
    if (marks.empty()) fail();
    auto n = marks.back(); marks.pop_back();
    if (n > stack.size()) fail(); return n;
  };
  auto item = [&](Value& dict, const Value& key, const Value& value) {
    if (dict.object->kind != Kind::Dict) fail();
    dict.object->metadata_only &= key.object->kind == Kind::String &&
      key.object->text == "_metadata" && value.object->kind == Kind::Dict;
    ++dict.object->entries;
  };
  if (byte() != 0x80 || byte() != 2) fail();
  out.assign(data, 2);
  while (pos < size) {
    const auto input_start = pos;
    const auto output_start = out.size();
    const auto op = byte();
    switch (op) {
      case 'c': {
        const auto module = line(); const auto name = line();
        const bool ordered = module == "collections" && name == "OrderedDict";
        push(ordered ? Kind::OrderedConstructor : Kind::Other, output_start);
        if (ordered) {
          out += "ctorch.jit._pickle\nrestore_type_tag\n";
          continue;
        }
        break;
      }
      case 'X': {
        const auto n = u32(); const auto p = take(n);
        push(Kind::String, output_start); stack.back().object->text.assign(data+p, n); break;
      }
      case 'U': { const auto n = byte(); take(n); push(Kind::Other, output_start); break; }
      case 'T': { const auto n = u32(); take(n); push(Kind::Other, output_start); break; }
      case 'K': take(1); push(Kind::Other, output_start); break;
      case 'M': take(2); push(Kind::Other, output_start); break;
      case 'J': take(4); push(Kind::Other, output_start); break;
      case 'G': take(8); push(Kind::Other, output_start); break;
      case 0x8a: { const auto n = byte(); take(n); push(Kind::Other, output_start); break; }
      case 'N': case 0x88: case 0x89: push(Kind::Other, output_start); break;
      case ')': push(Kind::EmptyTuple, output_start); break;
      case '}': push(Kind::Dict, output_start); break;
      case ']': push(Kind::Other, output_start); break;
      case '(': marks.push_back(stack.size()); break;
      case 'q': case 'r': {
        const auto id = op == 'q' ? std::uint32_t(byte()) : u32();
        require(1); memo[id] = stack.back().object; break;
      }
      case 'h': case 'j': {
        const auto id = op == 'h' ? std::uint32_t(byte()) : u32();
        const auto found = memo.find(id); if (found == memo.end()) fail();
        stack.push_back({found->second, output_start}); break;
      }
      case 't': case 'l': {
        const auto n = mark();
        const auto start = n < stack.size() ? stack[n].start : output_start;
        const bool empty = n == stack.size(); stack.resize(n);
        push(op == 't' && empty ? Kind::EmptyTuple : Kind::Other, start); break;
      }
      case 0x85: case 0x86: case 0x87: {
        const auto n = std::size_t(op - 0x84); require(n);
        const auto start = stack[stack.size()-n].start;
        stack.resize(stack.size()-n); push(Kind::Other, start); break;
      }
      case 'Q': require(1); stack.back().object = std::make_shared<Object>(); break;
      case 'R': {
        require(2); const auto args = stack.back(); stack.pop_back();
        auto callable = stack.back(); stack.pop_back();
        const bool ordered = callable.object->kind == Kind::OrderedConstructor;
        if (ordered) {
          // Only the empty constructor used by torch.save state_dict is admitted.
          if (args.object->kind != Kind::EmptyTuple || args.start + 1 != output_start || out[args.start] != ')') fail();
          out.resize(args.start);
          const std::string type = "Dict[str, Any]";
          out += "}X";
          for (unsigned i=0; i<4; ++i) out.push_back(char((type.size() >> (8*i)) & 255));
          out += type; out.push_back(char(0x86));
        }
        push(ordered ? Kind::Dict : Kind::Other, callable.start);
        stack.back().object->ordered = ordered; break;
      }
      case 's': {
        require(3); auto n=stack.size(); item(stack[n-3],stack[n-2],stack[n-1]); stack.resize(n-2); break;
      }
      case 'u': {
        const auto n=mark(); if (n==0 || (stack.size()-n)%2) fail();
        for (auto i=n; i<stack.size(); i+=2) item(stack[n-1],stack[i],stack[i+1]);
        stack.resize(n); break;
      }
      case 'a': require(2); stack.pop_back(); break;
      case 'e': { const auto n=mark(); if (!n) fail(); stack.resize(n); break; }
      case 'b': {
        // Python state_dict attaches only _metadata using a final BUILD. It is
        // module version information, not weights. Reject any other object state.
        require(2); const auto state=stack.back(); stack.pop_back();
        const auto root=stack.back().object;
        if (stack.size()!=1 || !root->ordered || state.object->kind!=Kind::Dict ||
            !state.object->metadata_only || state.object->entries!=1 ||
            pos+1!=size || data[pos]!='.' || !marks.empty()) fail();
        out.resize(state.start); continue;
      }
      case '.':
        if (pos!=size || stack.size()!=1 || !marks.empty()) fail();
        out.push_back('.'); return out;
      default: fail();
    }
    out.append(data+input_start,pos-input_start);
  }
  fail(); return {};
}
} // namespace terlan::checkpoint
