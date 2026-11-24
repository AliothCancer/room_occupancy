#ifndef RO_MATRIX
#define RO_MATRIX

#include <cassert>
#include <cstddef>
#include <iostream>
#include <ranges>
#include <span>
#include <vector>

/// ROW MAJOR
template <std::size_t ROWS, std::size_t COLS> class Matrix {
  std::vector<double> values;

public:
  // minimum is ROWS=1, COLS=1 for a scalar
  static_assert(ROWS > 0 && COLS > 0, "Dimensions must be non-zero");

  Matrix(double init_value) : values(COLS * ROWS, init_value) {}

  constexpr std::size_t rows() const noexcept { return ROWS; }
  constexpr std::size_t cols() const noexcept { return COLS; }

  void print_rows() const {

    for (auto i: iter_rows()) {
        std::cout << '[';
        for (auto j: i){
            std::cout << j << " ";
        }
        std::cout << "]\n";
    }
  }
  void print_cols() const {

    for (auto i: iter_cols()) {
        std::cout << '[';
        for (auto j: i){
            std::cout << j << " ";
        }
        std::cout << "]\n";
    }
  }

  auto iter_rows() const {
    return std::span<const double>{this->values} | std::views::chunk(COLS);
  }

  auto iter_rows_mut() {
    return std::span<double>{this->values} | std::views::chunk(COLS);
  }
  auto iter_col(long column_index) const {
    return std::span<const double>{this->values} | std::views::drop(column_index) |
           std::views::stride(COLS);
  }

  auto iter_col_mut(long column_index) {
    return std::span<double>{this->values} | std::views::drop(column_index) |
           std::views::stride(COLS);
  }

  auto iter_cols() const {
    return std::views::iota(std::size_t{0}, COLS) |
           std::views::transform(
               [this](auto column_index) { return iter_col(static_cast<long>(column_index)); });
  }
  auto iter_cols_mut() {
    return std::views::iota(std::size_t{0}, COLS) |
           std::views::transform(
               [this](auto column_index) { return iter_col_mut(static_cast<long>(column_index)); });
  }

  template <std::size_t COLS2>
  Matrix<COLS, COLS2> mat_mul(const Matrix<ROWS, COLS2> &rhs) const; // TODO!

  /// long is required here otherwise negative numbers are implicitly converted
  /// into unsigned integers (if used) and wrapping add is applied hiding
  /// overflow
  ///  for negative numbers bypassing the assertion.
  const double &operator()(long r, long c) const {
      check_bounds(r, c);
      return values[c + (r * COLS)];
  }

  void check_bounds(long r, long c) {
    // lower bounds checking
    assert(r >= 0 && c >= 0);
    // upper bounds checking
    assert(r < ROWS && c < COLS);
  }
};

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
#endif
