#ifndef RO_LOSS
#define RO_LOSS

#include "local_utils.hpp"
#include "matrix.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

template <Numeric T = double>
class SoftmaxCrossEntropy {
  Matrix<T> probs_;
  Matrix<T> grad_logits_;

public:
  explicit SoftmaxCrossEntropy(std::uint64_t batch_size, std::uint64_t num_classes = 2)
      : probs_(Shape{.rows = batch_size, .cols = num_classes}, T{}),
        grad_logits_(Shape{.rows = batch_size, .cols = num_classes}, T{}) {}

  // Calcola probabilità, restituisce la loss media L e prepara il gradiente G_2
  T forward_and_grad(const Matrix<T>& logits, std::span<const std::uint64_t> labels) {
    const std::uint64_t B = logits.rows();
    const std::uint64_t C = logits.cols();

    if (B != probs_.rows() || C != probs_.cols() || labels.size() != B) {
      throw std::invalid_argument("SoftmaxCrossEntropy: dimension mismatch");
    }

    T total_loss{};
    const T inv_B = T{1} / static_cast<T>(B);

    for (std::uint64_t i = 0; i < B; ++i) {
      const auto r = static_cast<std::int64_t>(i);
      const std::uint64_t y_i = labels[i];
      if (y_i >= C) {
        throw std::invalid_argument("SoftmaxCrossEntropy: invalid class label");
      }

      // 1. Trova il massimo m_i sulla riga per stabilità numerica
      T m_i = logits(r, 0);
      for (std::uint64_t c = 1; c < C; ++c) {
        m_i = std::max(m_i, logits(r, static_cast<std::int64_t>(c)));
      }

      // 2. Somma degli esponenziali shiftati
      T sum_exp{};
      for (std::uint64_t c = 0; c < C; ++c) {
        const T e = std::exp(logits(r, static_cast<std::int64_t>(c)) - m_i);
        probs_(r, static_cast<std::int64_t>(c)) = e;
        sum_exp += e;
      }

      // 3. Probabilità P_{i,c} e gradiente G_2 = (P - Y) / B
      for (std::uint64_t c = 0; c < C; ++c) {
        const auto col = static_cast<std::int64_t>(c);
        probs_(r, col) /= sum_exp;
        const T target = (c == y_i) ? T{1} : T{0};
        grad_logits_(r, col) = (probs_(r, col) - target) * inv_B;
      }

      // 4. Cross-entropy individuale l_i
      total_loss += -logits(r, static_cast<std::int64_t>(y_i)) + m_i + std::log(sum_exp);
    }

    return total_loss * inv_B;
  }

  [[nodiscard]] const Matrix<T>& probabilities() const noexcept { return probs_; }
  [[nodiscard]] const Matrix<T>& grad_logits() const noexcept { return grad_logits_; }
};

#endif
