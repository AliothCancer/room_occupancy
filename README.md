

# room_occupancy


```
# Csv serialization
csv_serialization.hpp

# Matrici
matrix.cpp
matrix.hpp

# Layer
layer.cpp
layer.hpp

# Activation function
activation_function.cpp
activation_function.hpp
```

# Library

## Prerequisites
- standard library: `>=C++23`

## matrix impl
```cpp
template <std::size_t ROWS, std::size_t COLS> class Matrix {
  std::vector<double> values;
  ...
}
 ```
### Usage
 - Example of instanciation:
```cpp
Matrix<3,2> m2({
        1,2,
        1,2,
        1,2,
    });

Matrix<2,1> me({4.0, 3.0});

// Equal expression
Matrix<1,1> me2(std::array{4.0});
Matrix<1,1> me2_1(4.0);

Matrix<13,23> me2_1(0.0);
```
Note:
The declared dimension through generics define how the inside vector is iterated

#### Iterators and access
Column and rows iterator as well as column and row getters are divided in mutable methods and non mutable methods.

**Justification 1: why not overload**
Here the choice to not use overload methods is justified because would hide the mutability in the context evaluation, instead of providing clear intention of the developer.

- Provided iterators methods:
  - `auto iter_row(long row_index) const;`
  - `auto iter_col(long column_index) const;`
  - `auto iter_cols() const;`
  - `auto iter_rows() const;`
  
  - `auto iter_row_mut(long row_index);`
  - `auto iter_col_mut(long column_index);`
  - `auto iter_rows_mut();`
  - `auto iter_cols_mut();`

  - `operator()(long row_index, long column_index)` 

All this methods are implemented using ranges, span and views.

**Justification 2: signed indexes**
The project specs says: `const and non-const operator()(r,c) using r * cols_ + c; reject r >= rows_ or c >= cols_`
Because of the implicit cast could occur silently and consequent possibly broken bounds checking due to overflow I decided to take in account negative integer that could accidentally be given as indexes, triggering throw/assertion (to be decided) *TODO!*.
https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#es106-dont-try-to-avoid-negative-values-by-using-unsigned



#### Linear Algebra
