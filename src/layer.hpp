#ifndef RO_LAYER
#define RO_LAYER

#include "activations.hpp"
#include "local_utils.hpp"
#include "matrix.hpp"
#include <cassert>
#include <cstdint>
#include <ranges>

template <Numeric T = double>
class Layer {
public:
  virtual ~Layer() = default;

  virtual const Matrix<T>& forward(const Matrix<T>& input) = 0;
  virtual const Matrix<T>& backward(const Matrix<T>& input) = 0;
  [[nodiscard]] virtual const Matrix<T>& output() const noexcept = 0;
};

template <Numeric T = double>
class DenseLayer : public Layer<T> {
  Matrix<T> weights_;
  Matrix<T> bias_;
  Matrix<T> output_;

  Matrix<T> grad_weights_;
  Matrix<T> grad_bias_;

public:
  DenseLayer(Shape input_shape, std::uint64_t out_features)
      : weights_(Shape{.rows = input_shape.cols, .cols = out_features}, T{}),
        bias_(Shape{.rows = 1, .cols = out_features}, T{}),
        output_(Shape{.rows = input_shape.rows, .cols = out_features}, T{}),
        grad_weights_(Shape{.rows = input_shape.cols, .cols = out_features}, T{}),
        grad_bias_(Shape{.rows = 1, .cols = out_features}, T{}) {}

  const Matrix<T>& forward(const Matrix<T>& input) override {
    mat_mul(output_, input, weights_, &bias_);
    return output_;
  }

  [[nodiscard]] const Matrix<T>& output() const noexcept override { return output_; }
};

template <class Act, Numeric T = double>
class ActivationLayer : public Layer<T> {
  Matrix<T> output_;

public:
  explicit ActivationLayer(Shape shape) : output_(shape, T{}) {}

  const Matrix<T>& forward(const Matrix<T>& input) override {
    assert(input.rows() == output_.rows() && input.cols() == output_.cols());

    for (auto [in_row, out_row] : std::views::zip(input.iter_rows(), output_.iter_rows_mut())) {
      for (std::uint64_t j = 0; j < input.cols(); ++j) {
        out_row[j] = Act::forward(in_row[j]);
      }
    }
    return output_;
  }

  [[nodiscard]] const Matrix<T>& output() const noexcept override { return output_; }
};

using ReLULayer = ActivationLayer<activations::ReLu, double>;
using SigmoidLayer = ActivationLayer<activations::Sigmoid, double>;

#endif
