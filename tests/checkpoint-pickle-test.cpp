#include "checkpoint_pickle.hpp"
#include <cassert>
#include <iostream>

int main() {
  using terlan::checkpoint::normalize_ordered_dicts;
  const std::string prefix = std::string("\x80\x02") + "ccollections\nOrderedDict\nq" + char(0) + ")Rq" + char(1);
  const auto valid = prefix + ".";
  const auto rewritten = normalize_ordered_dicts(valid.data(), valid.size());
  assert(rewritten.find("restore_type_tag") != std::string::npos);
  for (std::size_t n=0; n<valid.size(); ++n) {
    bool failed=false;
    try { normalize_ordered_dicts(valid.data(),n); } catch(const std::invalid_argument&) {failed=true;}
    assert(failed);
  }
  for (const auto& invalid : std::vector<std::string>{
      std::string("\x80\x04N."), std::string("\x80\x02h\x01."),
      prefix + "}b.", prefix + "}bN.", valid + "garbage",
      std::string("\x80\x02X\xff\xff\xff\xff"),
      std::string("\x80\x02")+"ccollections\nOrderedDict\n(K\x01tR."}) {
    bool failed=false;
    try { normalize_ordered_dicts(invalid.data(),invalid.size()); }
    catch(const std::invalid_argument&) {failed=true;}
    assert(failed);
  }
  std::cout << "checkpoint pickle opcode bounds and unsupported-state rejection: PASS\n";
}
