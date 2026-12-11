#ifndef RO_SEQUENTIAL
#define RO_SEQUENTIAL

#include "layer.hpp"
#include "matrix.hpp"
#include <concepts>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>

template <Numeric T = double>
class Sequential {
  std::vector<std::unique_ptr<Layer<T>>> layers_;

public:

  // Variadic constructor allowing explicit initialization with unique_ptrs:
  // Sequential<double> model(std::make_unique<DenseLayer<double>>(...), ...);
  template <typename... Layers>
    requires(sizeof...(Layers) > 0 && (std::derived_from<Layers, Layer<T>> && ...))
  explicit Sequential(std::unique_ptr<Layers>... layers) {
    (layers_.push_back(std::move(layers)), ...);
  }


  const Matrix<T>& forward(const Matrix<T>& input) {
    const Matrix<T>* current = &input;
    for (auto& layer : layers_) {
      current = &(layer->forward(*current));
    }
    return *current;
  }

  const Matrix<T>& backward(const Matrix<T>& grad_output) {
    const Matrix<T>* current_grad = &grad_output;

    for (auto& layer : layers_ | std::views::reverse) {
      current_grad = &layer->backward(*current_grad);
    }
    return *current_grad;
  }

  [[nodiscard]] const Matrix<T>& output() const {
    return layers_.back()->output();
  }

};

#endif
