# room_occupancy

A C++23 neural network library and room-occupancy detection project built using only the C++ standard library.

## Repository Structure

```text
.
├── CMakeLists.txt
├── AI_USAGE.md
├── README.md
├── src/
│   ├── main.cpp
│   ├── activations.hpp
│   ├── csv_deserialization.hpp
│   ├── dataframe.hpp
│   ├── layer.hpp
│   ├── local_utils.hpp
│   ├── loss.hpp
│   ├── matrix.hpp
│   └── sequential.hpp
└── tests/
    └── verify_architecture.cpp

```

## Prerequisites

* **Compiler:** `clang++` with C++23 support (`-std=c++23`)
* **Build System:** CMake `>= 3.20` (with CTest)
* **Dependencies:** C++23 Standard Library only (no third-party C++ dependencies)

## Build and Run

### 1. Configure and Build

From the project root directory, configure CMake and compile both the main executable (`ro_app`) and the test suite (`verify_tests`):

```bash
cmake -S . -B build
cmake --build build

```

*(Note: The project compiles with strict warning flags `-Wall -Wextra -Wpedantic -Werror` enabled.)*

### 2. Run the Main Application

```bash
./build/ro_app

```

### 3. Run the Tests

You can run the test suite either via CTest or by executing the test binary directly:

```bash
# Run via CTest with verbose output
ctest --test-dir build --output-on-failure -V

# Or run the test executable directly
./build/verify_tests

```

---

## Library Design

### Matrix Implementation (`src/matrix.hpp`)

`Matrix<T>` stores elements in a contiguous row-major `std::vector<T>`, constrained by the `Numeric` concept (`std::regular`, `std::totally_ordered`, `std::is_trivially_copyable_v`, and support for `+` and `*`):

```cpp
template <Numeric T> class Matrix {
  std::uint64_t rows_;
  std::uint64_t cols_;
  std::vector<T> values;
  ...
};

```

To prevent accidental heap allocations during training, implicit copy construction and copy assignment are deleted (`= delete`). Ownership transfers use `noexcept` move operations, while explicit copies require `.clone()` or in-place `.copy_from(...)`. 

*Note*: no `.clone()` is called as this ripgrep could confirm:
```sh
❯ rg "clone()" src
src/matrix.hpp
102:  [[nodiscard]] Matrix clone() const {
```

#### Usage

```cpp
// Initialize from a flat row-major initializer vector
Matrix<double> A(Shape{.rows = 2, .cols = 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});

// Initialize with a constant fill value
Matrix<double> zeros(Shape{.rows = 3, .cols = 4}, 0.0);

// Instantiate with a different Numeric type (e.g., masks)
Matrix<std::uint8_t> mask(Shape{.rows = 2, .cols = 2}, {1, 0, 0, 1});

```

*Note:* Dimensions (`rows_`, `cols_`) are stored in row-major layout and determine how the underlying contiguous buffer is partitioned into row and column views.

#### Iterators and Element Access

Row/column iterators and element getters are explicitly split into immutable (`const`) and mutable (`_mut`) methods:

* **Immutable views:**
* `[[nodiscard]] auto iter_rows() const;`
* `[[nodiscard]] auto iter_cols() const;`
* `[[nodiscard]] auto iter_row(std::int64_t row_index) const;`
* `[[nodiscard]] auto iter_col(std::int64_t column_index) const;`


* **Mutable views:**
* `auto iter_rows_mut();`
* `auto iter_cols_mut();`
* `[[nodiscard]] auto iter_row_mut(std::int64_t row_index);`
* `[[nodiscard]] auto iter_col_mut(std::int64_t column_index);`


* **Element access:**
* `T &operator()(std::int64_t row_index, std::int64_t column_index) &;`
* `const T &operator()(std::int64_t row_index, std::int64_t column_index) const &;`



All views are implemented with zero-copy `std::span` and C++23 `std::ranges::views` (`chunk`, `drop`, `stride`, `transform`) over the internal vector.

**Design Choice 1 — Explicit `_mut` naming instead of `const` overloading:**
Avoiding `const`/`non-const` overloads for row and column iterators prevents mutability from being hidden behind expression constness, making write intent explicit at every call site.

**Design Choice 2 — Signed 64-bit indices (`std::int64_t`):**
Using unsigned indices (`std::size_t` / `std::uint64_t`) causes negative values passed by mistake to silently wrap around into large positive integers before bounds checks run. Using `std::int64_t` with `check_bounds` (via `std::cmp_greater_equal`) catches both negative indices and upper-bound violations immediately, throwing `std::out_of_range` in accordance with [C++ Core Guideline ES.106](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#es106-dont-try-to-avoid-negative-values-by-using-unsigned).

#### Linear Algebra and Neural Network Components

* **`MatrixLike` concept & `TransposedView<T>`:** Both `Matrix<T>` and `TransposedView<T>` satisfy `MatrixLike`. Calling `m.transposed_view()` returns an $O(1)$, non-owning transposed view annotated with `[[clang::lifetimebound]]`, avoiding memory allocations during backpropagation (`W^T` and `X^T`).
* **In-place operations:** `mat_mul(z, x, w, bias)` and `zip_with_and_mut(out, a, b, op)` write directly into pre-allocated output buffers, throwing `std::invalid_argument` with exact shape diagnostics on dimension mismatches.
* **Polymorphic layers & `Sequential<T>`:** `DenseLayer<T>` and `ActivationLayer<Act, T>` inherit from `Layer<T>` and pre-allocate all forward/backward buffers at construction. `Sequential<T>` manages layers via `std::vector<std::unique_ptr<Layer<T>>>` and validates adjacent layer shapes once in its variadic constructor using `std::views::pairwise`.
* **Numerically stable loss:** `SoftmaxCrossEntropy<T>` subtracts the row-wise maximum logit before exponentiation to prevent overflow and computes fused softmax gradients.

---

## Dataset Attribution & Limitations

* **Dataset:** [Room Occupancy Estimation](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) (UCI Machine Learning Repository), Singh and Chaudhari, DOI: [`10.24432/C5P605`](https://doi.org/10.24432/C5P605), licensed under **CC BY 4.0**.
* **Limitations:** Adjacent sensor observations (sampled every ~30 seconds) are temporally correlated, so a random stratified split can yield optimistic accuracy estimates compared to a strictly temporal split. Additionally, four days of measurements in a single controlled room do not generalize to all building layouts or occupancy patterns.

```
