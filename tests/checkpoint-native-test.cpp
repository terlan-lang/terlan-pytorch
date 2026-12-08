#include "checkpoint.hpp"
#include <ATen/ATen.h>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  assert(argc == 2);
  c10::Dict<std::string, at::Tensor> weights;
  weights.insert("layer.weight", at::arange(6, at::TensorOptions().dtype(at::kFloat)).reshape({2,3}));
  weights.insert("layer.bias", at::tensor({1,2}, at::TensorOptions().dtype(at::kLong)));
  weights.insert("half", at::ones({3}, at::TensorOptions().dtype(at::kBFloat16)));
  auto archive = torch::pickle_save(c10::IValue(weights));
  { std::ofstream out(argv[1], std::ios::binary); out.write(archive.data(), archive.size()); }
  at::Tensor retained;
  {
    auto checkpoint = at::native::checkpoint_load(argv[1]);
    const auto names = checkpoint.names();
    assert(names->size() == 3 && (*names)[0] == "layer.weight");
    retained = checkpoint.tensor("layer.weight");
    assert(retained.sizes() == at::IntArrayRef({2,3}));
    assert(retained.scalar_type() == at::kFloat);
    assert(checkpoint.tensor("layer.bias").scalar_type() == at::kLong);
    assert(checkpoint.tensor("half").scalar_type() == at::kBFloat16);
    bool missing = false;
    try { checkpoint.tensor("missing"); } catch (const std::exception&) { missing = true; }
    assert(missing);
  }
  assert(retained.sum().item<float>() == 15.0f);
  const auto decoded = torch::pickle_load(archive);
  assert(at::native::checkpoint_from_value(decoded).tensor("layer.bias").sum().item<int64_t>() == 3);
  bool wrong_root = false;
  try { at::native::checkpoint_from_value(c10::IValue(int64_t(42))); }
  catch (const std::exception&) { wrong_root = true; }
  assert(wrong_root);
  c10::Dict<std::string, int64_t> invalid;
  invalid.insert("not_a_tensor", 42);
  bool wrong_value = false;
  try { at::native::checkpoint_from_value(c10::IValue(invalid)); }
  catch (const std::exception&) { wrong_value = true; }
  assert(wrong_value);
  bool invalid_archive = false;
  try { torch::pickle_load(std::vector<char>{0, char(255), 0}); }
  catch (const std::exception&) { invalid_archive = true; }
  assert(invalid_archive);
  bool missing_file = false;
  try { at::native::checkpoint_load(std::string(argv[1])+".missing"); }
  catch (const std::exception&) { missing_file = true; }
  assert(missing_file);
  std::cout << "checkpoint native ownership, dtypes, names, and errors: PASS\n";
}
