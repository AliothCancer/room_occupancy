#ifndef RO_MATRIX
#define RO_MATRIX

#include "activations.hpp"
#include "local_utils.hpp"
#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstdint>
#include <functional>
#include <iostream>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

template <class T>
concept Numeric = std::regular<T> && std::totally_ordered<T> &&
                  std::is_trivially_copyable_v<T> &&
                  requires(T a, T b) { // supports <,>,<=,>=,!=,==
                    { a + b } -> std::convertible_to<T>;
                    { a * b } -> std::convertible_to<T>;
                  };

static_assert(Numeric<double>);
// static_assert(Numeric<std::string>);
static_assert(Numeric<std::uint8_t>);

template <class M>
concept MatrixLike = requires(M &m, std::int64_t i) {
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

template <class A, class B>
concept SameShape = MatrixLike<A> && MatrixLike<B> && A::n_rows == B::n_rows &&
                    A::n_cols == B::n_cols;

template <std::uint64_t ROWS, std::uint64_t COLS, Numeric T> class Matrix;

template <std::uint64_t ROWS, std::uint64_t COLS, Numeric T>
class TransposedView;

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

  // here I copy values using the vector constructor
  [[nodiscard]] Matrix clone() const {
    return from_vector(std::vector<T>(values));
  }

  static constexpr std::uint64_t n_rows = ROWS;
  static constexpr std::uint64_t n_cols = COLS;

  using value_type = T;
  // minimum is ROWS=1, COLS=1 for a scalar
  static_assert(ROWS > 0 && COLS > 0, "Dimensions must be non-zero");

  explicit Matrix(T init_value) : values(COLS * ROWS, init_value) {}

  // necessary cstyle arrays to deduce array size from usage
  template <std::uint64_t N>
  explicit Matrix(const T (&arr)[N]) : values(arr, arr + N) {
    static_assert(ROWS * COLS == N);
  }

  bool operator==(const Matrix &) const = default;

  [[nodiscard]] constexpr std::uint64_t cols() const noexcept { return COLS; }
  [[nodiscard]] constexpr std::uint64_t rows() const noexcept { return ROWS; }

  // L-value gets copied
  [[nodiscard]] Matrix<COLS, ROWS, T> transpose() const & {
    return Matrix<COLS, ROWS, T>::from_vector(
        iter_cols() | std::views::join | std::ranges::to<std::vector<T>>());
  }
  // R-value gets moved
  [[nodiscard]] Matrix<COLS, ROWS, T> transpose() && {
    return Matrix<COLS, ROWS, T>::from_vector(
        std::move(*this).iter_cols() | std::views::join |
        std::ranges::to<std::vector<T>>());
  }

  [[nodiscard]] TransposedView<COLS, ROWS, T> transpose_view() const
      [[clang::lifetimebound]] {
    return TransposedView<COLS, ROWS, T>(*this);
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

  auto iter_rows() const {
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

  template <class Op>
    requires std::invocable<Op &, T &>
  void apply_mut(Op op) & {
    for (auto &i : values)
      op(i); // NOLINT(readability-braces-around-statements)
  }

  static Matrix from_vector(std::vector<T> &&values) {
    assert(values.size() == ROWS * COLS);
    return Matrix(from_vector_tag{}, std::move(values));
  }

  /// std::int64_t is required here otherwise negative numbers are implicitly
  /// converted into unsigned integers (if used) and wrapping add is applied
  /// hiding overflow of negative numbers bypassing corrupting the assertion
  /// logic.
  T &operator()(std::int64_t row_index, std::int64_t column_index) & {
    check_bounds(MatIndex{.row = row_index, .col = column_index},
                 MatBounds{.rows = ROWS, .cols = COLS});
    return values[column_index + (row_index * COLS)];
  }

  const T &operator()(std::int64_t row_index, std::int64_t column_index) const & {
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
  explicit TransposedView(const Matrix<COLS, ROWS, T> &m
                          [[clang::lifetimebound]])
      : mat(m) {}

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

  T &operator()(std::int64_t row_index, std::int64_t column_index) {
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


template <class Act = activations::Identity, MatrixLike X, MatrixLike W>
  requires(X::n_cols == W::n_rows &&
           std::same_as<typename X::value_type, typename W::value_type>)
void mat_mul(
    Matrix<X::n_rows, W::n_cols, typename X::value_type> &z,
    const X &x,
    const W &w,
    const Matrix<1, W::n_cols, typename X::value_type> *bias = nullptr) {
  using T = X::value_type;

  for (auto [i, row] : x.iter_rows() | std::views::enumerate) {
    for (auto [j, col] : w.iter_cols() | std::views::enumerate) {
      T acc = std::ranges::fold_left(
          std::views::zip_transform(std::multiplies<>{}, row, col), T{},
          std::plus<>{});
      if (bias) {
        acc += (*bias)(0, j); // bias 1 x OUT, broadcast sulle righe
      }
      z(i, j) = Act::forward(acc);
    }
  }
}

/// left is modified
template <std::uint64_t A_ROWS, std::uint64_t A_COLS, Numeric T, MatrixLike B>
  requires(A_COLS == B::n_cols && B::n_rows == 1 &&
           std::same_as<T, typename B::value_type>)
void add_bias_row_wise(Matrix<A_ROWS, A_COLS, T> &z, const B &bias) {
  for (auto a_row : z.iter_rows_mut()) {
    for (std::uint64_t i = 0; i < A_COLS; i++) {
      a_row[i] += bias.iter_rows()[0][i];
    }
  }
}

template <MatrixLike A, MatrixLike B, class Op>
  requires SameShape<A, B> &&
           std::convertible_to<typename B::value_type,
                               typename A::value_type> &&
           std::regular_invocable<Op &, typename A::value_type,
                                  typename B::value_type>
auto zip_with(const A &a, const B &b, Op op) {
  using TA = A::value_type;
  using TB = B::value_type;

  // removing references and get the resulting type of the operation
  using R = std::remove_cvref_t<std::invoke_result_t<Op &, TA, TB>>;

  auto out = std::views::zip_transform(op, a.iter_rows() | std::views::join,
                                       b.iter_rows() | std::views::join) |
             std::ranges::to<std::vector<R>>();

  return Matrix<A::n_rows, A::n_cols, R>::from_vector(std::move(out));
}

/// Left argument define the output `Numeric` type and right must be convertible
/// to left
template <MatrixLike A, MatrixLike B>
Matrix<A::n_rows, A::n_cols, typename A::value_type>
element_wise_add(const A &a, const B &b) {
  return zip_with(a, b, std::plus<>{});
}
/// Left argument define the output `Numeric` type and right must be convertible
/// to left
template <MatrixLike A, MatrixLike B>
auto element_wise_sub(const A &a, const B &b) {
  return zip_with(a, b, std::minus<>{});
}
/// Left argument define the output `Numeric` type and right must be convertible
/// to left
template <MatrixLike A, MatrixLike B>
auto element_wise_mul(const A &a, const B &b) {
  return zip_with(a, b, std::multiplies<>{});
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
