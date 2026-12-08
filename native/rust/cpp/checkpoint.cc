#include "checkpoint.hpp"
#include "checkpoint_pickle.hpp"
#include <torch/csrc/jit/serialization/unpickler.h>
#include <torch/csrc/jit/serialization/storage_context.h>
#include <algorithm>
#include <cstring>
#include <sstream>
#include <limits>
#include <stdexcept>

namespace at::native {
namespace {
thread_local std::string last_checkpoint_error;
template<class F> auto checkpoint_operation(F operation) -> decltype(operation()) {
  last_checkpoint_error.clear();
  try { return operation(); }
  catch (const std::exception& error) {
    last_checkpoint_error = std::string(error.what()).substr(0, 4096);
    throw;
  } catch (...) {
    last_checkpoint_error = "unknown native checkpoint error";
    throw;
  }
}
}
std::unique_ptr<std::string> checkpoint_last_error() {
  return std::make_unique<std::string>(last_checkpoint_error);
}

Checkpoint::Checkpoint(const c10::IValue& value) {
  if (!value.isGenericDict()) {
    throw std::invalid_argument("checkpoint must contain a named tensor dictionary");
  }
  const auto dictionary = value.toGenericDict();
  for (const auto& entry : dictionary) {
    if (!entry.key().isString() || !entry.value().isTensor()) {
      throw std::invalid_argument("checkpoint entries must have string keys and tensor values");
    }
    weights_.insert(entry.key().toStringRef(), entry.value().toTensor());
  }
}

std::unique_ptr<std::vector<std::string>> Checkpoint::names() const {
  auto result = std::make_unique<std::vector<std::string>>();
  result->reserve(weights_.size());
  for (const auto& entry : weights_) result->push_back(entry.key());
  return result;
}

at::Tensor Checkpoint::tensor(std::string_view name) const {
  // Copy the Tensor handle (reference-counted storage), never a borrowed pointer.
  return checkpoint_operation([&] { return weights_.at(std::string(name)); });
}

Checkpoint checkpoint_from_value(const c10::IValue& value) {
  return checkpoint_operation([&] { return Checkpoint(value); });
}

namespace {
c10::IValue read_checkpoint_value(caffe2::serialize::PyTorchStreamReader& archive) {
  constexpr std::size_t max_pickle_bytes = 64 * 1024 * 1024;
  if (archive.getRecordSize("data.pkl") > max_pickle_bytes)
    throw std::invalid_argument("checkpoint pickle metadata exceeds 64 MiB");
  if (archive.hasRecord("byteorder")) {
    auto [order, size] = archive.getRecord("byteorder");
    const std::string byteorder(static_cast<const char*>(order.get()), size);
    const std::uint16_t one = 1;
    const bool little = *reinterpret_cast<const unsigned char*>(&one) == 1;
    if (byteorder != (little ? "little" : "big"))
      throw std::invalid_argument("checkpoint byte order differs from this host");
  }
  auto [pickle, size] = archive.getRecord("data.pkl");
  const auto normalized = terlan::checkpoint::normalize_ordered_dicts(
      static_cast<const char*>(pickle.get()), size);
  std::size_t offset = 0;
  torch::jit::Unpickler unpickler(
      [&](char* destination, std::size_t requested) {
        const auto count = std::min(requested, normalized.size() - offset);
        std::memcpy(destination, normalized.data() + offset, count);
        offset += count; return count;
      }, nullptr, nullptr,
      [&](const std::string& key) {
        return std::get<0>(archive.getRecord("data/" + key));
      }, std::nullopt, false, torch::jit::Unpickler::defaultTypeParser,
      std::make_shared<torch::jit::DeserializationStorageContext>());
  unpickler.set_version(archive.version());
  return unpickler.parse_ivalue();
}
}

Checkpoint checkpoint_load(std::string_view path) {
  return checkpoint_operation([&] {
    if (path.find('\0') != std::string_view::npos)
      throw std::invalid_argument("checkpoint path contains a null byte");
    // One open archive supplies metadata and storage; model bytes stay native.
    caffe2::serialize::PyTorchStreamReader archive{std::string(path)};
    return Checkpoint(read_checkpoint_value(archive));
  });
}
c10::IValue checkpoint_decode(const std::vector<char>& bytes) {
  return checkpoint_operation([&] {
    std::istringstream input(std::string(bytes.begin(), bytes.end()), std::ios::binary);
    caffe2::serialize::PyTorchStreamReader archive{&input};
    return read_checkpoint_value(archive);
  });
}
} // namespace at::native
