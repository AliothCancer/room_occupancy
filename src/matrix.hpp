#ifndef RO_MATRIX
#define RO_MATRIX

#include "activations.hpp"
#include "local_utils.hpp"
#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstdint>
#include <format>
#include <functional>
#include <iostream>
#include <ranges>
#include <span>
#include <tuple>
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

template <Numeric T> class Matrix;
template <Numeric T> class TransposedView;



// Runtime shape compatibility checks (since dimensions are dynamic in Matrix<T>)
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
      : rows_(std::exchange(rhs.rows_, 0)),
        cols_(std::exchange(rhs.cols_, 0)),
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
    // minimum is rows=1, cols=1 for a scalar
    assert(rows_ > 0 && cols_ > 0 && "Dimensions must be non-zero");
    if (values.size() != rows_ * cols_) {
        std::cerr << "Matrix dimension mismatch: got " << values.size()
                  << " elements, expected " << rows_ << "x" << cols_
                  << " (" << rows_ * cols_ << ")\n";
        assert(false);
    }
  }

  // here I copy values using the vector constructor
  [[nodiscard]] Matrix clone() const {
    return Matrix(Shape(rows_, cols_), std::vector<T>(values));
  }

  explicit Matrix(Shape shape, T init_value = T{})
      : rows_(shape.rows), cols_(shape.cols), values(rows_ * cols_, init_value) {
    assert(rows_ > 0 && cols_ > 0 && "Dimensions must be non-zero");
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

  [[nodiscard]] TransposedView<T> transpose_view() const
      [[clang::lifetimebound]] {
    return TransposedView<T>(*this);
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

template <Numeric T> class TransposedView {
  const Matrix<T> &mat;

public:
  TransposedView(const TransposedView &) = default;
  TransposedView &operator=(const TransposedView &) = delete;

  using value_type = T;

  explicit TransposedView(const Matrix<T> &m [[clang::lifetimebound]])
      : mat(m) {}

  [[nodiscard]] std::uint64_t rows() const noexcept { return mat.cols(); }
  [[nodiscard]] std::uint64_t cols() const noexcept { return mat.rows(); }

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

  const T &operator()(std::int64_t row_index,
                      std::int64_t column_index) const {
    check_bounds(MatIndex{.row = row_index, .col = column_index},
                 Shape{.rows = rows(), .cols = cols()});
    return mat(column_index, row_index);
  }
};

static_assert(MatrixLike<Matrix<double>>);
static_assert(MatrixLike<TransposedView<double>>);
static_assert(MatrixLike<Matrix<std::uint8_t>>);
static_assert(MatrixLike<TransposedView<std::uint8_t>>);
// static_assert(MatrixLike<TransposedView<std::string>>); // should fail

// ABSTRACT MATRIX OP

template <class Act = activations::Identity, MatrixLike Z, MatrixLike X, MatrixLike W, MatrixLike B>
  requires std::convertible_to<typename Z::value_type, typename X::value_type>
  && std::convertible_to<typename Z::value_type, typename W::value_type>
void mat_mul(Z &z, const X &x, const W &w,
             const B *bias = nullptr) {
  using T = X::value_type;

  assert(x.cols() == w.rows());
  assert(z.rows() == x.rows() && z.cols() == w.cols());
  if (bias) {
    assert(bias->rows() == 1 && bias->cols() == w.cols());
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

/// left is modified
template <Numeric T, MatrixLike B>
  requires std::same_as<T, typename B::value_type>
void add_bias_row_wise(Matrix<T> &z, const B &bias) {
  assert(z.cols() == bias.cols() && bias.rows() == 1);

  for (auto a_row : z.iter_rows_mut()) {
    for (std::uint64_t i = 0; i < z.cols(); i++) {
      a_row[i] += bias.iter_rows()[0][i];
    }
  }
}

template <MatrixLike A, MatrixLike B, class Op>
  requires std::convertible_to<typename B::value_type,
                               typename A::value_type> &&
           std::regular_invocable<Op &, typename A::value_type,
                                  typename B::value_type>
auto zip_with(const A &a, const B &b, Op op) {
  using TA = A::value_type;
  using TB = B::value_type;

  assert(a.rows() == b.rows() && a.cols() == b.cols());

  // removing references and get the resulting type of the operation
  using R = std::remove_cvref_t<std::invoke_result_t<Op &, TA, TB>>;

  auto out = std::views::zip_transform(op, a.iter_rows() | std::views::join,
                                       b.iter_rows() | std::views::join) |
             std::ranges::to<std::vector<R>>();

  return Matrix<R>(a.rows(), a.cols(), std::move(out));
}

/// Left argument define the output `Numeric` type and right must be convertible
/// to left
template <MatrixLike A, MatrixLike B>
Matrix<typename A::value_type> element_wise_add(const A &a, const B &b) {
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
