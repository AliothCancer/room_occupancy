
// #include "dataframe.hpp"

#include "dataframe.hpp"
#include "layer.hpp"
#include "local_utils.hpp"
#include "loss.hpp"
#include "matrix.hpp"
#include "sequential.hpp"

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <ranges>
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
  try {
    constexpr std::uint64_t ROWS = 10129;
    constexpr std::uint64_t COLS = 16;
    constexpr std::uint64_t batch_size = 32;
    constexpr std::uint64_t epochs = 500;
    constexpr double learning_rate = 0.05;
    constexpr std::uint32_t RANDOM_SEED = 42;

    std::string dataset_path = get_dataset_path();
    UciDataFrame<ROWS, COLS> df(dataset_path, batch_size);

    // Architecture 16 -> 8 (ReLU) -> 2 (raw logits, no Sigmoid)
    Sequential<double, RANDOM_SEED> net(
        std::make_unique<DenseLayer<double>>(
            "Dense1", Shape{.rows = batch_size, .cols = 16}, 8),
        std::make_unique<ReLULayer>(
            "Relu1", Shape{.rows = batch_size, .cols = 8}),
        std::make_unique<DenseLayer<double>>(
            "Dense2", Shape{.rows = batch_size, .cols = 8}, 2));

    SoftmaxCrossEntropy<double> cost(batch_size, 2);

    for (std::uint64_t epoch = 0; epoch < epochs; ++epoch) {
      double epoch_loss = 0.0;
      std::uint64_t num_batches = 0;

      for (const auto &[feat_batch, output_batch] :
           std::views::zip(df.batches_of_features, df.batches_of_output)) {
        const auto &logits = net.forward(feat_batch);
        epoch_loss += cost.forward_and_grad(logits, output_batch);
        net.backward(cost.grad_logits());
        net.update(learning_rate);
        ++num_batches;
      }

      if (epoch % 499 == 0 || epoch == epochs - 1) {
        std::cout << "Epoch " << epoch
                  << " | loss: " << (epoch_loss / static_cast<double>(num_batches))
                  << '\n';
      }
    }

    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
