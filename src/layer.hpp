#ifndef RO_LAYER
#define RO_LAYER

#include "activations.hpp"
#include "local_utils.hpp"
#include "matrix.hpp"
#include <algorithm>
#include <concepts>
#include <cstdint>
#include <exception>
#include <format>
#include <functional>
#include <random>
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

  virtual void init_weights(std::mt19937 & /*rng*/) {}
  virtual const Matrix<T> &forward(const Matrix<T> &input) = 0;
  virtual const Matrix<T> &backward(const Matrix<T> &grad_output) = 0;
  [[nodiscard]] virtual Shape input_shape() const noexcept = 0;
  [[nodiscard]] virtual const Matrix<T> &output() const noexcept = 0;
  virtual void update(double lr = learning_rate) = 0;
};

template <Numeric T = double> class DenseLayer : public Layer<T> {
  Shape input_shape_;
  Matrix<T> weights_;
  Matrix<T> bias_;
  Matrix<T> output_;
  const Matrix<T> *input_cache_{nullptr};
  Matrix<T> grad_input_;

  Matrix<T> grad_weights_;
  Matrix<T> grad_bias_;

public:
  DenseLayer(std::string name, Shape input_shape, std::uint64_t out_hidd_features)
      : Layer<T>(std::move(name)),
        input_shape_(input_shape),
        weights_(Shape{.rows = input_shape.cols, .cols = out_hidd_features}, T{}),
        bias_(Shape{.rows = 1, .cols = out_hidd_features}, T{}),
        output_(Shape{.rows = input_shape.rows, .cols = out_hidd_features}, T{}),
        grad_input_(input_shape, T{}),
        grad_weights_(Shape{.rows = input_shape.cols, .cols = out_hidd_features}, T{}),
        grad_bias_(Shape{.rows = 1, .cols = out_hidd_features}, T{}) {}

  void init_weights([[maybe_unused]] std::mt19937 &rng) override {
    if constexpr (std::floating_point<T>) {
      weights_ =
          Matrix<T>(Shape{.rows = weights_.rows(), .cols = weights_.cols()}, rng);
    }
  }

  const Matrix<T> &forward(const Matrix<T> &input) override {
    try {
      mat_mul(output_, input, weights_, &bias_);
      input_cache_ = &input;
      return output_;
    } catch (const std::exception &e) {
      throw std::invalid_argument(
          std::format("DenseLayer '{}' forward failed: {}", this->name(), e.what()));
    }
  }

  const Matrix<T> &backward(const Matrix<T> &grad_output) override {
    try {
      if (input_cache_ == nullptr) {
        throw std::logic_error("backward called before forward");
      }

      // grad_weights_ = input_cache_^T * grad_output
      mat_mul(grad_weights_, input_cache_->transposed_view(), grad_output);

      // grad_bias_ = sum over rows of grad_output
      for (std::uint64_t j = 0; j < grad_output.cols(); ++j) {
        grad_bias_(0, j) = std::ranges::fold_left(
            grad_output.iter_col(static_cast<std::int64_t>(j)), T{}, std::plus<>{});
      }

      // grad_input_ = grad_output * weights_^T
      mat_mul(grad_input_, grad_output, weights_.transposed_view());

      return grad_input_;
    } catch (const std::exception &e) {
      throw std::invalid_argument(
          std::format("DenseLayer '{}' backward failed: {}", this->name(), e.what()));
    }
  }

  void update(double lr = Layer<T>::learning_rate) override {
    const T step = static_cast<T>(lr);
    zip_with_and_mut(weights_, weights_, grad_weights_,
                     [step](const T &w, const T &gw) { return w - (step * gw); });
    zip_with_and_mut(bias_, bias_, grad_bias_,
                     [step](const T &b, const T &gb) { return b - (step * gb); });
  }

  [[nodiscard]] Shape input_shape() const noexcept override {
    return input_shape_;
  }

  [[nodiscard]] const Matrix<T> &output() const noexcept override {
    return output_;
  }

  [[nodiscard]] Matrix<T> &weights() noexcept { return weights_; }
  [[nodiscard]] MatrixView<T> weights() const noexcept { return weights_; }
  [[nodiscard]] Matrix<T> &bias() noexcept { return bias_; }
  [[nodiscard]] MatrixView<T> bias() const noexcept { return bias_; }
  [[nodiscard]] MatrixView<T> grad_weights() const noexcept { return grad_weights_; }
  [[nodiscard]] MatrixView<T> grad_bias() const noexcept { return grad_bias_; }
};

template <class Act, Numeric T = double>
class ActivationLayer : public Layer<T> {
  Shape input_shape_;
  Matrix<T> output_;
  const Matrix<T> *input_cache_{nullptr};
  Matrix<T> grad_input_;

public:
  ActivationLayer(std::string name, Shape shape)
      : Layer<T>(std::move(name)), input_shape_(shape), output_(shape, T{}),
        grad_input_(shape, T{}) {}

  const Matrix<T> &forward(const Matrix<T> &input) override {
    try {
      zip_with_and_mut(output_, input, input, [](const T &x, const T & /*_*/){
          return Act::forward(x);
      });
      input_cache_ = &input;
      return output_;

    } catch (const std::exception &e) {
      throw std::invalid_argument(std::format(
          "ActivationLayer '{}' forward failed: {}", this->name(), e.what()));
    }
  }

  const Matrix<T> &backward(const Matrix<T> &grad_output) override {
    try {
      if (input_cache_ == nullptr) {
        throw std::logic_error("backward called before forward");
      }
      zip_with_and_mut(grad_input_, grad_output, *input_cache_,
                       [](const T &gout, const T &in) { return gout * Act::backward(in); });
      return grad_input_;
    } catch (const std::exception &e) {
      throw std::invalid_argument(std::format(
          "ActivationLayer '{}' backward failed: {}", this->name(), e.what()));
    }
  }

  void update(double /*lr*/ = Layer<T>::learning_rate) override {}

  [[nodiscard]] Shape input_shape() const noexcept override {
    return input_shape_;
  }

  [[nodiscard]] const Matrix<T> &output() const noexcept override {
    return output_;
  }
};

using ReLULayer = ActivationLayer<activations::ReLu, double>;
using SigmoidLayer = ActivationLayer<activations::Sigmoid, double>;

#endif
