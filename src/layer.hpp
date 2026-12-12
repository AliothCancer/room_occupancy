#ifndef RO_LAYER
#define RO_LAYER

#include "activations.hpp"
#include "local_utils.hpp"
#include "matrix.hpp"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>

template <Numeric T = double> class Layer {
  std::string name_;

public:
  static constexpr double learning_rate = 0.05;
  explicit Layer(std::string name) : name_(std::move(name)) {}
  virtual ~Layer() = default;

  [[nodiscard]] const std::string &name() const noexcept { return name_; }

  virtual const Matrix<T> &forward(const Matrix<T> &input) = 0;
  virtual const Matrix<T> &backward(const Matrix<T> &grad_output) = 0;
  [[nodiscard]] virtual const Matrix<T> &output() const noexcept = 0;
  virtual void update(double lr = learning_rate) = 0;
};

template <Numeric T = double> class DenseLayer : public Layer<T> {
  Matrix<T> weights_;
  Matrix<T> bias_;
  Matrix<T> output_;
  Matrix<T> input_cache_;
  Matrix<T> grad_input_;

  Matrix<T> grad_weights_;
  Matrix<T> grad_bias_;

public:
  DenseLayer(std::string name, Shape input_shape, std::uint64_t out_hidd_features)
      : Layer<T>(std::move(name)),
        weights_(Shape{.rows = input_shape.cols, .cols = out_hidd_features}, T{}),
        bias_(Shape{.rows = 1, .cols = out_hidd_features}, T{}),
        output_(Shape{.rows = input_shape.rows, .cols = out_hidd_features}, T{}),
        input_cache_(input_shape, T{}),
        grad_input_(input_shape, T{}),
        grad_weights_(Shape{.rows = input_shape.cols, .cols = out_hidd_features}, T{}),
        grad_bias_(Shape{.rows = 1, .cols = out_hidd_features}, T{}) {}

  const Matrix<T> &forward(const Matrix<T> &input) override {
    if (!has_same_shape(input, input_cache_)) {
      throw std::invalid_argument("DenseLayer::forward: shape mismatch");
    }
    input_cache_ = input.clone();
    mat_mul(output_, input, weights_, &bias_);
    return output_;
  }

  const Matrix<T> &backward(const Matrix<T> &grad_output) override {
    if (!has_same_shape(grad_output, output_)) {
      throw std::invalid_argument("DenseLayer::backward: shape mismatch");
    }

    constexpr const Matrix<T> *no_bias = nullptr;

    // grad_weights_ = input_cache_^T * grad_output
    mat_mul(grad_weights_, input_cache_.transpose_view(), grad_output, no_bias);

    // grad_bias_ = sum over rows of grad_output
    for (std::uint64_t j = 0; j < grad_output.cols(); ++j) {
      grad_bias_(0, j) = std::ranges::fold_left(
          grad_output.iter_col(static_cast<std::int64_t>(j)), T{}, std::plus<>{});
    }

    // grad_input_ = grad_output * weights_^T
    mat_mul(grad_input_, grad_output, weights_.transpose_view(), no_bias);

    return grad_input_;
  }

  void update(double lr = Layer<T>::learning_rate) override {
    const T step = static_cast<T>(lr);
    for (std::uint64_t i = 0; i < weights_.rows(); ++i) {
      for (std::uint64_t j = 0; j < weights_.cols(); ++j) {
        weights_(i, j) -= step * grad_weights_(i, j);
      }
    }
    for (std::uint64_t j = 0; j < bias_.cols(); ++j) {
      bias_(0, j) -= step * grad_bias_(0, j);
    }
  }

  [[nodiscard]] const Matrix<T> &output() const noexcept override {
    return output_;
  }

  [[nodiscard]] Matrix<T> &weights() noexcept { return weights_; }
  [[nodiscard]] const Matrix<T> &weights() const noexcept { return weights_; }
  [[nodiscard]] Matrix<T> &bias() noexcept { return bias_; }
  [[nodiscard]] const Matrix<T> &bias() const noexcept { return bias_; }
  [[nodiscard]] const Matrix<T> &grad_weights() const noexcept { return grad_weights_; }
  [[nodiscard]] const Matrix<T> &grad_bias() const noexcept { return grad_bias_; }
};

template <class Act, Numeric T = double>
class ActivationLayer : public Layer<T> {
  Matrix<T> output_;
  Matrix<T> input_cache_;
  Matrix<T> grad_input_;

public:
  ActivationLayer(std::string name, Shape shape)
      : Layer<T>(std::move(name)), output_(shape, T{}), input_cache_(shape, T{}),
        grad_input_(shape, T{}) {}

  const Matrix<T> &forward(const Matrix<T> &input) override {
    if (!has_same_shape(input, output_)) {
      throw std::invalid_argument("ActivationLayer::forward: shape mismatch");
    }
    input_cache_ = input.clone();

    for (auto [in_row, out_row] :
         std::views::zip(input.iter_rows(), output_.iter_rows_mut())) {
      for (std::uint64_t j = 0; j < input.cols(); ++j) {
        out_row[j] = Act::forward(in_row[j]);
      }
    }
    return output_;
  }

  const Matrix<T> &backward(const Matrix<T> &grad_output) override {
    if (!has_same_shape(grad_output, output_)) {
      throw std::invalid_argument("ActivationLayer::backward: shape mismatch");
    }
    for (auto [in_row, gout_row, gin_row] :
         std::views::zip(input_cache_.iter_rows(), grad_output.iter_rows(),
                         grad_input_.iter_rows_mut())) {
      for (std::uint64_t j = 0; j < grad_output.cols(); ++j) {
        gin_row[j] = gout_row[j] * Act::backward(in_row[j]);
      }
    }
    return grad_input_;
  }

  void update(double /*lr*/ = Layer<T>::learning_rate) override {}

  [[nodiscard]] const Matrix<T> &output() const noexcept override {
    return output_;
  }
};

using ReLULayer = ActivationLayer<activations::ReLu, double>;
using SigmoidLayer = ActivationLayer<activations::Sigmoid, double>;

#endif
