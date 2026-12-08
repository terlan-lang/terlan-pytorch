#pragma once

#include <ATen/core/ivalue.h>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <torch/serialize.h>

namespace at::native {

// Owns tensor references independently of the deserialized IValue.
class Checkpoint {
 public:
  explicit Checkpoint(const c10::IValue& value);
  std::unique_ptr<std::vector<std::string>> names() const;
  at::Tensor tensor(std::string_view name) const;
 private:
  c10::Dict<std::string, at::Tensor> weights_;
};

Checkpoint checkpoint_from_value(const c10::IValue& value);
Checkpoint checkpoint_load(std::string_view path);
c10::IValue checkpoint_decode(const std::vector<char>& bytes);
std::unique_ptr<std::string> checkpoint_last_error();

} // namespace at::native
