#ifndef RO_MATRIX
#define RO_MATRIX

#include "local_utils.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstdint>
#include <functional>
#include <iostream>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

template <class T>
concept Numeric = std::regular<T> && std::totally_ordered<T> &&
                  requires(T a, T b) { // supports <,>,<=,>=,!=,==
                    { a + b } -> std::convertible_to<T>;
                    { a * b } -> std::convertible_to<T>;
                  };

static_assert(Numeric<double>);
// static_assert(Numeric<std::string>);
static_assert(Numeric<std::uint8_t>);

template <class M>
concept MatrixLike = requires(const M &m, std::int64_t i) {
  typename M::value_type;
  requires Numeric<typename M::value_type>;
  { M::n_rows } -> std::convertible_to<std::uint64_t>;
  { M::n_cols } -> std::convertible_to<std::uint64_t>;
  m.iter_rows();
  m.iter_cols();
  m.iter_col(i);
  m.iter_row(i);
  m.print_rows();
  m.print_cols();
  { m(i, i) } -> std::convertible_to<typename M::value_type>;
};

template <std::uint64_t ROWS, std::uint64_t COLS, Numeric T = double>
class Matrix;

template <std::uint64_t ROWS, std::uint64_t COLS, Numeric T = double>
class TransposedView;
template <MatrixLike A, MatrixLike B>
  requires(A::n_cols == B::n_rows &&
           std::same_as<typename A::value_type, typename B::value_type>)
auto mat_mul(const A &a, const B &b);

/// ROW MAJOR
template <std::uint64_t ROWS, std::uint64_t COLS, Numeric T> class Matrix {

  // must be private
  std::vector<T> values;

  // used for building a Matrix from an array without ambigous usage {0.0} is an
  // integer or a vector or an array
  struct from_vector_tag {};

  Matrix(from_vector_tag, // NOLINT(readability-named-parameter)
         std::vector<T> values_)
      : values(std::move(values_)) {}

public:
  Matrix(const Matrix &) = delete;
  Matrix &operator=(const Matrix &) = delete;
  Matrix(Matrix &&) = default;
  Matrix &operator=(Matrix &&) = default;

  Matrix clone() const { return from_vector(std::vector<T>(values)); }

  static constexpr std::uint64_t n_rows = ROWS;
  static constexpr std::uint64_t n_cols = COLS;

  using value_type = T;
  // minimum is ROWS=1, COLS=1 for a scalar
  static_assert(ROWS > 0 && COLS > 0, "Dimensions must be non-zero");

  Matrix(T init_value) : values(COLS * ROWS, init_value) {}
  Matrix(std::array<T, ROWS * COLS> values_)
      : values(values_.begin(), values_.end()) {}

  bool operator==(const Matrix &) const = default;

  [[nodiscard]] constexpr std::uint64_t cols() const noexcept { return COLS; }
  [[nodiscard]] constexpr std::uint64_t rows() const noexcept { return ROWS; }

  [[nodiscard]] Matrix<COLS, ROWS> transpose() const {
    auto flat =
        iter_cols() | std::views::join | std::ranges::to<std::vector<T>>();
    return Matrix<COLS, ROWS>::from_vector(std::move(flat));
  }

  [[nodiscard]] auto transpose_view() const [[clang::lifetimebound]] {
    return TransposedView<COLS, ROWS>(*this);
  }

  void print_rows() const {

    for (auto i : iter_rows()) {
      std::cout << '[';
      for (auto j : i) {
        std::cout << j << " ";
      }
      std::cout << "]\n";
    }
  }
  void print_cols() const {

    for (auto i : iter_cols()) {
      std::cout << '[';
      for (auto j : i) {
        std::cout << j << " ";
      }
      std::cout << "]\n";
    }
  }

  [[nodiscard]] auto iter_rows() const {
    return std::span<const T>{this->values} | std::views::chunk(COLS);
  }

  auto iter_rows_mut() {
    return std::span<T>{this->values} | std::views::chunk(COLS);
  }

  [[nodiscard]] auto iter_row(std::int64_t row_index) const {
    check_bounds(MatIndex{.row = row_index, .col = 0},
                 MatBounds{.rows = ROWS, .cols = COLS});
    return iter_rows()[static_cast<std::uint64_t>(row_index)];
  }

  [[nodiscard]] auto iter_row_mut(std::int64_t row_index) {
    check_bounds(MatIndex{.row = row_index, .col = 0},
                 MatBounds{.rows = ROWS, .cols = COLS});
    return iter_rows_mut()[static_cast<std::uint64_t>(row_index)];
  }

  [[nodiscard]] auto iter_col(std::int64_t column_index) const {
    check_bounds(MatIndex{.row = 0, .col = column_index},
                 MatBounds{.rows = ROWS, .cols = COLS});
    return std::span<const T>{this->values} | std::views::drop(column_index) |
           std::views::stride(COLS);
  }

  [[nodiscard]] auto iter_col_mut(std::int64_t column_index) {
    check_bounds(MatIndex{.row = 0, .col = column_index},
                 MatBounds{.rows = ROWS, .cols = COLS});
    return std::span<T>{this->values} | std::views::drop(column_index) |
           std::views::stride(COLS);
  }

  [[nodiscard]] auto iter_cols() const {
    return std::views::iota(std::uint64_t{0}, COLS) |
           std::views::transform([this](auto column_index) {
             return iter_col(static_cast<std::int64_t>(column_index));
           });
  }
  auto iter_cols_mut() {
    return std::views::iota(std::uint64_t{0}, COLS) |
           std::views::transform([this](auto column_index) {
             return iter_col_mut(static_cast<std::int64_t>(column_index));
           });
  }

  static Matrix from_vector(std::vector<double> &&values) {
    assert(values.size() == ROWS * COLS); // NOLINT(misc-static-assert)
    return Matrix(from_vector_tag{}, std::move(values));
  }

  /// std::int64_t is required here otherwise negative numbers are implicitly
  /// converted into unsigned integers (if used) and wrapping add is applied
  /// hiding overflow of negative numbers bypassing corrupting the assertion
  /// logic.
  const double &operator()(std::int64_t row_index,
                           std::int64_t column_index) const {
    check_bounds(MatIndex{.row = row_index, .col = column_index},
                 MatBounds{.rows = ROWS, .cols = COLS});
    return values[column_index + (row_index * COLS)];
  }
};

template <std::uint64_t ROWS, std::uint64_t COLS, Numeric T>
class TransposedView {
  const Matrix<COLS, ROWS, T> &mat;

public:
  TransposedView(TransposedView &) = default;
  TransposedView &operator=(TransposedView &) = delete;

  using value_type = T;
  static constexpr std::uint64_t n_rows = ROWS;
  static constexpr std::uint64_t n_cols = COLS;
  explicit TransposedView(const Matrix<COLS, ROWS, T> &m [[clang::lifetimebound]]) : mat(m) {}

  [[nodiscard]] auto iter_cols() const { return mat.iter_rows(); }
  [[nodiscard]] auto iter_rows() const { return mat.iter_cols(); }
  [[nodiscard]] auto iter_row(std::int64_t row_index) const {
    return mat.iter_col(row_index);
  }
  [[nodiscard]] auto iter_col(std::int64_t column_index) const {
    return mat.iter_row(column_index);
  }
  void print_cols() const { mat.print_rows(); }
  void print_rows() const { mat.print_cols(); }
  const T &operator()(std::int64_t row_index, std::int64_t column_index) const {
    check_bounds(MatIndex{.row = row_index, .col = column_index},
                 MatBounds{.rows = ROWS, .cols = COLS});
    return mat(column_index, row_index);
  }
};

static_assert(MatrixLike<Matrix<2, 3, double>>);
static_assert(MatrixLike<TransposedView<3, 2, double>>);
static_assert(MatrixLike<Matrix<2, 3, std::uint8_t>>);
static_assert(MatrixLike<TransposedView<3, 2, std::uint8_t>>);
// static_assert(MatrixLike<TransposedView<3, 2, std::string>>); // should fail

// ABSTRACT MATRIX OP

template<std::uint64_t ROWS, std::uint64_t COLS, Numeric T>
 auto add_bias(Matrix<ROWS, COLS, T> &mat, T bias) {
     for (auto i: mat.values){
         *i += bias;
     }
 }

template <MatrixLike A, MatrixLike B>
  requires(A::n_cols == B::n_rows &&
           std::same_as<typename A::value_type, typename B::value_type>)
auto mat_mul(const A &a, const B &b) {
  std::vector<typename A::value_type> new_values;
  new_values.reserve(A::n_rows * B::n_cols);

  for (auto row : a.iter_rows()) {
    for (auto col : b.iter_cols()) {
      auto sum_el = std::views::zip_transform(std::multiplies<>{}, row, col);
      double el_ij = std::ranges::fold_left(sum_el, 0.0, std::plus<>{});
      new_values.push_back(el_ij);
    }
  }
  return Matrix<A::n_rows, B::n_cols, typename A::value_type>::from_vector(
      std::move(new_values));
}



#endif
/*
 * 1 2 3
 * 4 5 6
 *                0 1 2 3 4 5
 * Row major:    [1,2,3,4,5,6]
 * Column major: [1,4,2,5,3,6]
 *
 * ROWS = 2
 * COLS = 3
 *
 * values.get(col=2, row=0)
 * row * COLS + col
 *
 */
