#ifndef RO_SEQUENTIAL
#define RO_SEQUENTIAL

#include "layer.hpp"
#include "local_utils.hpp"
#include "matrix.hpp"
#include <concepts>
#include <cstdint>
#include <format>
#include <memory>
#include <random>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>

template <Numeric T = double, std::uint64_t RANDOM_SEED = 42> class Sequential {
  std::mt19937 rng_{static_cast<std::mt19937::result_type>(RANDOM_SEED)};
  std::vector<std::unique_ptr<Layer<T>>> layers_;

public:
  // Variadic constructor allowing explicit initialization with unique_ptrs:
  // Sequential<double> model(std::make_unique<DenseLayer<double>>(...), ...);
  template <typename... Layers>
    requires(sizeof...(Layers) > 0 &&
             (std::derived_from<Layers, Layer<T>> && ...))
  explicit Sequential(std::unique_ptr<Layers>... layers) {

    // initial check
    if ((!layers || ...)) {
      throw std::invalid_argument("Sequential: null layer pointer");
    }
    (layers_.push_back(std::move(layers)), ...);

    for (auto &layer : layers_) {
      layer->init_weights(rng_);
    }

    for (const auto &[prev, next] : layers_ | std::views::pairwise) {
      const auto &prev_out = prev->output();
      const Shape next_in = next->input_shape();

      if (prev_out.rows() != next_in.rows || prev_out.cols() != next_in.cols) {
        throw std::invalid_argument(
            std::format("Sequential: incompatible shapes between '{}' ({}x{}) "
                        "and '{}' ({}x{})",
                        prev->name(), prev_out.rows(), prev_out.cols(),
                        next->name(), next_in.rows, next_in.cols));
      }
    }
  }

  const Matrix<T> &forward(const Matrix<T> &input) {
    const Matrix<T> *current = &input;
    for (auto &layer : layers_) {
      current = &layer->forward(*current);
    }
    return *current;
  }

  const Matrix<T> &backward(const Matrix<T> &grad_output) {
    const Matrix<T> *current_grad = &grad_output;

    for (auto &layer : layers_ | std::views::reverse) {
      current_grad = &layer->backward(*current_grad);
    }
    return *current_grad;
  }

  void update(double lr = Layer<T>::learning_rate) {
    for (auto &layer : layers_) {
      layer->update(lr);
    }
  }

  [[nodiscard]] const Matrix<T> &output() const {
    return layers_.back()->output();
  }
};

#endif
