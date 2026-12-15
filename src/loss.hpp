#ifndef RO_LOSS
#define RO_LOSS

#include "local_utils.hpp"
#include "matrix.hpp"
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <format>
#include <functional>
#include <ranges>
#include <stdexcept>

template <Numeric T = double> class SoftmaxCrossEntropy {
  Matrix<T> probs_;
  Matrix<T> grad_logits_;

public:
  explicit SoftmaxCrossEntropy(std::uint64_t batch_size,
                               std::uint64_t num_classes = 2)
      : probs_(Shape{.rows = batch_size, .cols = num_classes}, T{}),
        grad_logits_(Shape{.rows = batch_size, .cols = num_classes}, T{}) {
    if (batch_size == 0 || num_classes == 0) {
      throw std::invalid_argument(
          "SoftmaxCrossEntropy: batch_size and num_classes must be non-zero");
    }
  }

  // Calcola probabilità, restituisce la loss media L e prepara il gradiente G_2
  template <MatrixLike Logits, MatrixLike Targets>
    requires std::same_as<typename Logits::value_type, T> &&
             std::convertible_to<typename Targets::value_type, T>
  T forward_and_grad(const Logits &logits, const Targets &targets) {
    const std::uint64_t B = logits.rows();
    const std::uint64_t C = logits.cols();

    if (!has_same_shape(logits, probs_)) {
      throw std::invalid_argument(std::format(
          "SoftmaxCrossEntropy: logits shape mismatch, expected {}x{}, got {}x{}",
          probs_.rows(), probs_.cols(), B, C));
    }
    if (!has_same_shape(logits, targets)) {
      throw std::invalid_argument(std::format(
          "SoftmaxCrossEntropy: targets shape mismatch, expected {}x{}, got {}x{}",
          B, C, targets.rows(), targets.cols()));
    }

    T total_loss{};
    const T inv_B = T{1} / static_cast<T>(B);

    for (auto [logit_row, target_row, prob_row] : std::views::zip(
             logits.iter_rows(), targets.iter_rows(), probs_.iter_rows_mut())) {
      // 1. Massimo m_i sulla riga per stabilità numerica
      const T m_i = std::ranges::max(logit_row);

      // 2. Esponenziali shiftati exp(z_{i,c} - m_i) e loro somma
      std::ranges::transform(logit_row, prob_row.begin(),
                             [m_i](const T &z) { return std::exp(z - m_i); });

      const T sum_exp = std::ranges::fold_left(prob_row, T{}, std::plus<>{});
      const T log_sum_exp = std::log(sum_exp);

      // 3. Normalizzazione in probabilità P_{i,c}
      std::ranges::transform(prob_row, prob_row.begin(),
                             [sum_exp](const T &e) { return e / sum_exp; });

      // 4. Cross-entropy individuale l_i = -sum_c Y_{i,c} * (z_{i,c} - m_i - log(sum_exp))
      total_loss += std::ranges::fold_left(
          std::views::zip_transform(
              [m_i, log_sum_exp](const T &z, const auto &y) {
                const T y_val = static_cast<T>(y);
                return (y_val != T{}) ? -y_val * (z - m_i - log_sum_exp) : T{};
              },
              logit_row, target_row),
          T{}, std::plus<>{});
    }

    // 5. Gradiente G_2 = (P - Y) / B
    zip_with_and_mut(grad_logits_, probs_, targets,
                     [inv_B](const T &p, const auto &y) {
                       return (p - static_cast<T>(y)) * inv_B;
                     });

    return total_loss * inv_B;
  }

  [[nodiscard]] const Matrix<T> &probabilities() const noexcept {
    return probs_;
  }
  [[nodiscard]] const Matrix<T> &grad_logits() const noexcept {
    return grad_logits_;
  }
};

#endif
