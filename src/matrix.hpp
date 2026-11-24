#ifndef RO_MATRIX
#define RO_MATRIX

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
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

  auto iter_row(long row_index) const {
    check_bounds(row_index, 0);
    return iter_rows()[static_cast<std::size_t>(row_index)];
  }

  auto iter_row_mut(long row_index) {
    check_bounds(row_index, 0);
    return iter_rows_mut()[static_cast<std::size_t>(row_index)];
  }

  auto iter_col(long column_index) const {
    check_bounds(0, column_index);
    return std::span<const double>{this->values} | std::views::drop(column_index) |
           std::views::stride(COLS);
  }

  auto iter_col_mut(long column_index) {
    check_bounds(0, column_index);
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
  Matrix<ROWS, COLS2> mat_mul(const Matrix<COLS, COLS2> &rhs) const{
      std::vector<double> new_values;

      for (auto [row_index, row]: std::views::enumerate(iter_rows())){
          for (auto [col_index, col]: std::views::enumerate(rhs.iter_cols())){
              auto sum_el = std::views::zip_transform(std::multiplies<>{}, row, col);

              double el_ij = std::ranges::fold_left(sum_el, 0.0, std::plus<>{});

              new_values.push_back(el_ij);
          }
      }
  }

  /// long is required here otherwise negative numbers are implicitly converted
  /// into unsigned integers (if used) and wrapping add is applied hiding
  /// overflow of negative numbers bypassing the assertion.
  const double &operator()(long row_index, long column_index) const {
      check_bounds(row_index, column_index);
      return values[column_index + (row_index * COLS)];
  }

  void check_bounds(long row_index, long column_index) {
    // lower bounds checking
    assert(row_index >= 0 && column_index >= 0);
    // upper bounds checking
    assert(row_index < ROWS && column_index < COLS);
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
