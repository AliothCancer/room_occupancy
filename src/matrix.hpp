#ifndef RO_MATRIX
#define RO_MATRIX

#include "activations.hpp"
#include "local_utils.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <format>
#include <functional>
#include <iostream>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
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
concept MatrixLike = requires(const M &m, std::int64_t i) {
  typename M::value_type;
  requires Numeric<typename M::value_type>;
  { m.rows() } -> std::convertible_to<std::uint64_t>;
  { m.cols() } -> std::convertible_to<std::uint64_t>;
  m.iter_rows();
  m.iter_cols();
  m.iter_col(i);
  m.iter_row(i);
  m.print_rows();
  m.print_cols();
  { m(i, i) } -> std::convertible_to<typename M::value_type>;
};

enum class ViewLayout : std::uint8_t {
  Normal,
  Transposed,
};

template <Numeric T> class Matrix;

template <Numeric T, ViewLayout Layout = ViewLayout::Normal> class MatrixView;

template <Numeric T>
using TransposedView = MatrixView<T, ViewLayout::Transposed>;

// Runtime and comptime (if possible) shape compatibility checks
template <MatrixLike A, MatrixLike B>
[[nodiscard]] constexpr bool has_same_shape(const A &a, const B &b) noexcept {
  return a.rows() == b.rows() && a.cols() == b.cols();
}

template <MatrixLike A, MatrixLike B>
[[nodiscard]] constexpr bool can_mat_mul(const A &a, const B &b) noexcept {
  return a.cols() == b.rows();
}

/// ROW MAJOR
template <Numeric T> class Matrix {
  // must be private
  std::uint64_t rows_;
  std::uint64_t cols_;
  std::vector<T> values;

public:
  using value_type = T;

  // disable implicit copy
  Matrix(const Matrix &) = delete;
  Matrix &operator=(const Matrix &) = delete;

  // allow taking ownership of another matrix
  Matrix(Matrix &&rhs) noexcept
      : rows_(std::exchange(rhs.rows_, 0)), cols_(std::exchange(rhs.cols_, 0)),
        values(std::move(rhs.values)) {}

  Matrix &operator=(Matrix &&rhs) noexcept {
    if (this != &rhs) {
      rows_ = std::exchange(rhs.rows_, 0);
      cols_ = std::exchange(rhs.cols_, 0);
      values = std::move(rhs.values);
    }
    return *this;
  }

  Matrix(Shape shape, std::vector<T> values_)
      : rows_(shape.rows), cols_(shape.cols), values(std::move(values_)) {
    if (rows_ == 0 || cols_ == 0) {
      throw std::invalid_argument(std::format(
          "Matrix: dimensions must be non-zero, got {}x{}", rows_, cols_));
    }
    if (values.size() != rows_ * cols_) {
      throw std::invalid_argument(std::format(
          "Matrix: dimension mismatch, got {} elements, expected {}x{} ({})",
          values.size(), rows_, cols_, rows_ * cols_));
    }
  }

  // here I copy values using the vector constructor
  [[nodiscard]] Matrix clone() const {
    return Matrix(Shape(rows_, cols_), std::vector<T>(values));
  }

  void copy_from(const Matrix<T> &src) {
    if (!has_same_shape(*this, src)) {
      throw std::invalid_argument(std::format(
          "Matrix::copy_from: shape mismatch, expected {}x{}, got {}x{}", rows_,
          cols_, src.rows_, src.cols_));
    }
    std::ranges::copy(src.values, values.begin());
  }

  explicit Matrix(Shape shape, T init_value = T{})
      : rows_(shape.rows), cols_(shape.cols),
        values(rows_ * cols_, init_value) {
    assert(rows_ > 0 && cols_ > 0 && "Dimensions must be non-zero");
  }

  // Xavier/Glorot uniform initialization U(-a, a) with a = sqrt(6 / (rows +
  // cols))
  template <std::uniform_random_bit_generator Gen>
    requires std::floating_point<T>
  Matrix(Shape shape, Gen &rng) : rows_(shape.rows), cols_(shape.cols) {
    assert(rows_ > 0 && cols_ > 0 && "Dimensions must be non-zero");
    const T limit = std::sqrt(T{6} / static_cast<T>(rows_ + cols_));
    const std::uint64_t total = rows_ * cols_;
    values.reserve(total);
    std::uniform_real_distribution<T> dist(-limit, limit);
    for (std::uint64_t i = 0; i < total; ++i) {
      values.push_back(dist(rng));
    }
  }

  // necessary cstyle arrays to deduce array size from usage
  template <std::uint64_t N>
  explicit Matrix(Shape shape, const T (&arr)[N])
      : rows_(shape.rows), cols_(shape.cols), values(arr, arr + N) {
    assert(rows_ > 0 && cols_ > 0 && "Dimensions must be non-zero");
    assert(rows_ * cols_ == N && "rows_={rows_}, cols_={cols_}");
  }

  bool operator==(const Matrix &) const = default;

  [[nodiscard]] std::uint64_t cols() const noexcept { return cols_; }
  [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }

  /// L-value gets copied
  [[nodiscard]] Matrix<T> transpose() const & {
    return Matrix<T>(Shape(cols_, rows_),
                     iter_cols() | std::views::join |
                         std::ranges::to<std::vector<T>>());
  }

  /// R-value gets moved
  [[nodiscard]] Matrix<T> transpose() && {
    if (rows_ == 1 || cols_ == 1) {
      return Matrix<T>(Shape(cols_, rows_), std::move(values));
    }
    return Matrix<T>(Shape(cols_, rows_),
                     std::move(*this).iter_cols() | std::views::join |
                         std::ranges::to<std::vector<T>>());
  }

  [[nodiscard]] MatrixView<T, ViewLayout::Normal> view() const
      [[clang::lifetimebound]] {
    return MatrixView<T, ViewLayout::Normal>(*this);
  }

  [[nodiscard]] MatrixView<T, ViewLayout::Transposed> transposed_view() const
      [[clang::lifetimebound]] {
    return MatrixView<T, ViewLayout::Transposed>(*this);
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
    return std::span<const T>{this->values} | std::views::chunk(cols_);
  }

  auto iter_rows_mut() {
    return std::span<T>{this->values} | std::views::chunk(cols_);
  }

  [[nodiscard]] auto iter_row(std::int64_t row_index) const {
    check_bounds(MatIndex{.row = row_index, .col = 0},
                 Shape{.rows = rows_, .cols = cols_});
    return iter_rows()[static_cast<std::uint64_t>(row_index)];
  }

  [[nodiscard]] auto iter_row_mut(std::int64_t row_index) {
    check_bounds(MatIndex{.row = row_index, .col = 0},
                 Shape{.rows = rows_, .cols = cols_});
    return iter_rows_mut()[static_cast<std::uint64_t>(row_index)];
  }

  [[nodiscard]] auto iter_col(std::int64_t column_index) const {
    check_bounds(MatIndex{.row = 0, .col = column_index},
                 Shape{.rows = rows_, .cols = cols_});
    return std::span<const T>{this->values} | std::views::drop(column_index) |
           std::views::stride(cols_);
  }

  [[nodiscard]] auto iter_col_mut(std::int64_t column_index) {
    check_bounds(MatIndex{.row = 0, .col = column_index},
                 Shape{.rows = rows_, .cols = cols_});
    return std::span<T>{this->values} | std::views::drop(column_index) |
           std::views::stride(cols_);
  }

  [[nodiscard]] auto iter_cols() const {
    return std::views::iota(std::uint64_t{0}, cols_) |
           std::views::transform([this](auto column_index) {
             return iter_col(static_cast<std::int64_t>(column_index));
           });
  }

  auto iter_cols_mut() {
    return std::views::iota(std::uint64_t{0}, cols_) |
           std::views::transform([this](auto column_index) {
             return iter_col_mut(static_cast<std::int64_t>(column_index));
           });
  }

  template <class Op>
    requires requires(Op &op, const T &x) {
      { op(x) } -> std::convertible_to<T>;
    }
  void apply_mut(Op op) & {
    for (auto &i : values) {
      i = op(std::as_const(i));
    }
  }

  /// std::int64_t is required here otherwise negative numbers are implicitly
  /// converted into unsigned integers (if used) and wrapping add is applied
  /// hiding overflow of negative numbers bypassing/corrupting the assertion
  /// logic.
  T &operator()(std::int64_t row_index, std::int64_t column_index) & {
    check_bounds(MatIndex{.row = row_index, .col = column_index},
                 Shape{.rows = rows_, .cols = cols_});
    return values[static_cast<std::uint64_t>(column_index) +
                  (static_cast<std::uint64_t>(row_index) * cols_)];
  }

  const T &operator()(std::int64_t row_index,
                      std::int64_t column_index) const & {
    check_bounds(MatIndex{.row = row_index, .col = column_index},
                 Shape{.rows = rows_, .cols = cols_});
    return values[static_cast<std::uint64_t>(column_index) +
                  (static_cast<std::uint64_t>(row_index) * cols_)];
  }
};

template <Numeric T, ViewLayout Layout> class MatrixView {
  const Matrix<T> &mat;

public:
  using value_type = T;

  MatrixView(const MatrixView &) = default;
  MatrixView &operator=(const MatrixView &) = delete;

  explicit MatrixView(const Matrix<T> &m [[clang::lifetimebound]]) : mat(m) {}

  [[nodiscard]] std::uint64_t rows() const noexcept {
    if constexpr (Layout == ViewLayout::Normal) {
      return mat.rows();
    } else {
      return mat.cols();
    }
  }

  [[nodiscard]] std::uint64_t cols() const noexcept {
    if constexpr (Layout == ViewLayout::Normal) {
      return mat.cols();
    } else {
      return mat.rows();
    }
  }

  [[nodiscard]] auto iter_rows() const {
    if constexpr (Layout == ViewLayout::Normal) {
      return mat.iter_rows();
    } else {
      return mat.iter_cols();
    }
  }

  [[nodiscard]] auto iter_cols() const {
    if constexpr (Layout == ViewLayout::Normal) {
      return mat.iter_cols();
    } else {
      return mat.iter_rows();
    }
  }

  [[nodiscard]] auto iter_row(std::int64_t row_index) const {
    if constexpr (Layout == ViewLayout::Normal) {
      return mat.iter_row(row_index);
    } else {
      return mat.iter_col(row_index);
    }
  }

  [[nodiscard]] auto iter_col(std::int64_t column_index) const {
    if constexpr (Layout == ViewLayout::Normal) {
      return mat.iter_col(column_index);
    } else {
      return mat.iter_row(column_index);
    }
  }

  void print_rows() const {
    if constexpr (Layout == ViewLayout::Normal) {
      mat.print_rows();
    } else {
      mat.print_cols();
    }
  }

  void print_cols() const {
    if constexpr (Layout == ViewLayout::Normal) {
      mat.print_cols();
    } else {
      mat.print_rows();
    }
  }

  [[nodiscard]] auto transposed_view() const noexcept {
    constexpr ViewLayout Flipped = (Layout == ViewLayout::Normal)
                                       ? ViewLayout::Transposed
                                       : ViewLayout::Normal;
    return MatrixView<T, Flipped>(mat);
  }

  const T &operator()(std::int64_t row_index, std::int64_t column_index) const {
    check_bounds(MatIndex{.row = row_index, .col = column_index},
                 Shape{.rows = rows(), .cols = cols()});
    if constexpr (Layout == ViewLayout::Normal) {
      return mat(row_index, column_index);
    } else {
      return mat(column_index, row_index);
    }
  }
};

static_assert(MatrixLike<Matrix<double>>);
static_assert(MatrixLike<MatrixView<double, ViewLayout::Normal>>);
static_assert(MatrixLike<MatrixView<double, ViewLayout::Transposed>>);
static_assert(MatrixLike<TransposedView<double>>);
static_assert(MatrixLike<Matrix<std::uint8_t>>);
static_assert(MatrixLike<MatrixView<std::uint8_t, ViewLayout::Normal>>);
static_assert(MatrixLike<MatrixView<std::uint8_t, ViewLayout::Transposed>>);
static_assert(MatrixLike<TransposedView<std::uint8_t>>);
// static_assert(MatrixLike<TransposedView<std::string>>); // should fail

// ABSTRACT MATRIX OP

template <class Act = activations::Identity, MatrixLike X, MatrixLike W,
          Numeric T, MatrixLike B = Matrix<T>>
  requires activations::ActivationFunc<Act, T> &&
           std::convertible_to<T, typename X::value_type> &&
           std::convertible_to<T, typename W::value_type> &&
           std::convertible_to<typename B::value_type, T>
void mat_mul(Matrix<T> &z, const X &x, const W &w, const B *bias = nullptr) {

  if (!can_mat_mul(x, w)) {
    throw std::invalid_argument(std::format(
        "mat_mul: incompatible inner dimensions, x is {}x{} and w is {}x{}",
        x.rows(), x.cols(), w.rows(), w.cols()));
  }
  if (z.rows() != x.rows() || z.cols() != w.cols()) {
    throw std::invalid_argument(
        std::format("mat_mul: output shape mismatch, expected {}x{} for "
                    "({}x{})*({}x{}), got {}x{}",
                    x.rows(), w.cols(), x.rows(), x.cols(), w.rows(), w.cols(),
                    z.rows(), z.cols()));
  }
  if (bias && (bias->rows() != 1 || bias->cols() != w.cols())) {
    throw std::invalid_argument(
        std::format("mat_mul: bias shape mismatch, expected 1x{}, got {}x{}",
                    w.cols(), bias->rows(), bias->cols()));
  }

  for (auto [i, row] : x.iter_rows() | std::views::enumerate) {
    for (auto [j, col] : w.iter_cols() | std::views::enumerate) {
      T acc = std::ranges::fold_left(
          std::views::zip_transform(std::multiplies<>{}, row, col), T{},
          std::plus<>{});
      if (bias) {
        acc += (*bias)(0, j); // bias 1 x OUT, broadcast on the rows
      }
      z(i, j) = Act::forward(acc);
    }
  }
}

template <Numeric R, MatrixLike A, MatrixLike B, class Op>
  requires std::convertible_to<typename B::value_type,
                               typename A::value_type> &&
           std::regular_invocable<Op &, typename A::value_type,
                                  typename B::value_type> &&
           std::convertible_to<
               std::invoke_result_t<Op &, typename A::value_type,
                                    typename B::value_type>,
               R>
void zip_with_and_mut(Matrix<R> &out, const A &a, const B &b, Op op) {
  if (!has_same_shape(a, b)) {
    throw std::invalid_argument(
        std::format("zip_with: input shape mismatch, a is {}x{} and b is {}x{}",
                    a.rows(), a.cols(), b.rows(), b.cols()));
  }
  if (!has_same_shape(out, a)) {
    throw std::invalid_argument(std::format(
        "zip_with: output shape mismatch, expected {}x{}, got {}x{}", a.rows(),
        a.cols(), out.rows(), out.cols()));
  }

  for (auto [dst, lhs, rhs] :
       std::views::zip(out.iter_rows_mut() | std::views::join,
                       a.iter_rows() | std::views::join,
                       b.iter_rows() | std::views::join)) {
    dst = static_cast<R>(op(lhs, rhs));
  }
}

#endif
/*
- 1 2 3
- 4 5 6
-                0 1 2 3 4 5
- Row major:    [1,2,3,4,5,6]
- Column major: [1,4,2,5,3,6]
 *
- ROWS = 2
- COLS = 3
 *
- values.get(col=2, row=0)
- row * COLS + col
 *
 */
