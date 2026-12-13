
// #include "dataframe.hpp"

#include "dataframe.hpp"
#include "layer.hpp"
#include "local_utils.hpp"
#include "matrix.hpp"
#include "sequential.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
// #include <array>
// #include <cstdint>
// #include <iostream>
// #include <ranges>
// #include <utility>
// #include <vector>

[[nodiscard]] std::string get_dataset_path() { // NOLINT(misc-use-internal-linkage)
  const char *raw = std::getenv("DATASET_PATH");
  std::string path = (raw != nullptr) ? raw : "";

  if (path.empty()) {
    throw std::runtime_error(
        "Environment variable DATASET_PATH is not set or is empty");
  }

  const std::filesystem::path fs_path{path};
  std::error_code ec;

  if (!std::filesystem::exists(fs_path, ec)) {
    throw std::runtime_error(std::format("Dataset file not found: '{}'", path));
  }
  if (!std::filesystem::is_regular_file(fs_path, ec)) {
    throw std::runtime_error(
        std::format("Dataset path is not a regular file: '{}'", path));
  }

  return path;
}

int main() {
  const std::uint64_t ROWS = 10129;
  const std::uint64_t COLS = 16;
  std::string dataset_path;
  try {
    dataset_path = get_dataset_path();
  } catch (std::runtime_error &e) {
    std::cout << e.what() << '\n';
    return 1;
  }
  UciDataFrame<ROWS, COLS> df(dataset_path);

  constexpr std::uint64_t batch_size = 32;
  const uint64_t RANDOM_SEED = 42;
  Sequential<double, RANDOM_SEED> net(
      std::make_unique<DenseLayer<double>>(
          "Dense1", Shape{.rows = batch_size, .cols = 16}, 8),
      std::make_unique<ReLULayer>("Relu1",
                                  Shape{.rows = batch_size, .cols = 8}),
      std::make_unique<DenseLayer<double>>(
          "Dense2", Shape{.rows = batch_size, .cols = 8}, 2),
      std::make_unique<SigmoidLayer>("Sigmoid",
                                     Shape{.rows = batch_size, .cols = 2}));

  const Matrix<double> &logits =
      net.forward(Matrix<double>(Shape(32, 16), 1.45));

  logits.print_rows();
  return 0;
}
