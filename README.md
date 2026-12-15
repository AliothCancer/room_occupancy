# room_occupancy

A C++23 neural network library and room-occupancy detection project built from scratch using only the C++ standard library.

# Disclaimer
The project is not complete but the 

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
    └── library_test.cpp

```

## Prerequisites

* **Compiler:** `clang++` (tested with clang version 18.1.3 on ubuntu 24.04) with C++23 support (`-std=c++23`)
* **C++ Standard Library:** `libstdc++ >= 13` (GCC 13+ standard library, default on Ubuntu 24.04 LTS) or `libc++ >= 17`.
* **Build System:** CMake >= 3.20 (with CTest)
* **Dependencies:** C++23 Standard Library only (no third-party C++ libraries)

## Build and Run

The project compiles with strict warning flags (`-Wall -Wextra -Wpedantic -Werror -Wdangling-else -Wreturn-local-addr -Wpessimizing-move -Wredundant-move`) and provides helper shell scripts in the repository root for building, testing, and running in both Debug and Release modes.

### 1. Compile (Debug & Release)

* **Development / Debug build (`./compile`):** default configuration (`-g`, `-O0`, runtime `assert`s enabled); compiles both `ro_app` and `verify_tests`:
  ```bash
  ./compile
  # Equivalent to:
  # cmake -S . -B build && cmake --build build --parallel
  ```

* **Release build (`./compile_release`):** optimized configuration (`-O2 -DNDEBUG`); compiles only `ro_app` (skipping `verify_tests`, which relies on debug `assert`s):
  ```bash
  ./compile_release
  # Equivalent to:
  # cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release && cmake --build build-release --parallel
  ```

### 2. Run Tests

After building in Debug mode (`./compile`), execute the architectural and mathematical test suite using `./run_test` or `ctest` directly:

```bash
./run_test
# Equivalent to:
# ctest --test-dir build --output-on-failure -V
# (or directly: ./build/verify_tests)
```

### 3. Run the Application (Debug & Release)

Set `DATASET_PATH` to the original UCI `Occupancy_Estimation.csv` file, then launch either the Debug or Release executable:

```bash
export DATASET_PATH=/path/to/Occupancy_Estimation.csv

# Run Debug binary (./build/ro_app)
./run

# Run Release binary (./build-release/ro_app)
./run_release
```

### 1. Development Build (Debug, Default)

Builds both the main application (`ro_app`) and the unit test executable (`verify_tests`) with debug symbols (`-g`), no optimizations (`-O0`), and runtime `assert` checks enabled:

```bash
cmake -S . -B build
cmake --build build --parallel

```

Run the tests (via CTest or directly):

```bash
ctest --test-dir build --output-on-failure -V
# or
./build/verify_tests

```

### 3. Run the Application

Set the `DATASET_PATH` environment variable pointing to the original UCI `Occupancy_Estimation.csv` file and launch the executable:

```bash
export DATASET_PATH=/path/to/Occupancy_Estimation.csv
./build-release/ro_app
```

---

## Architecture & C++23 Design

### 1. Generic Matrix & Non-Owning Views (`src/matrix.hpp`)

`Matrix<T>` stores elements in a contiguous row-major `std::vector<T>`, constrained by the `Numeric` concept (`std::regular`, `std::totally_ordered`, `std::is_trivially_copyable_v`, and support for `+` and `*`):

```cpp
template <Numeric T> class Matrix {
  std::uint64_t rows_;
  std::uint64_t cols_;
  std::vector<T> values;
  ...
};

```

* **Generic Type Reuse & Avoided Duplication:** `Matrix<T>` and `MatrixView<T, Layout>` are instantiated with multiple numeric types—such as `double` for weights, activations, and gradients, and `std::uint8_t` for one-hot target matrices and discrete masks—sharing the exact same contiguous storage, bounds checking, row/column range views, and element-wise operations without duplicating container or view logic.
* **Explicit Ownership:** Implicit copy construction and copy assignment are deleted (`= delete`) to prevent accidental heap allocations during forward/backward passes. Ownership transfers use `noexcept` move operations, while explicit copies require `.clone()` or in-place `.copy_from(...)`.
* **Zero-Copy Views (`MatrixView` & `TransposedView`):** `MatrixView<T, ViewLayout::Normal>` and `TransposedView<T>` (`MatrixView<T, ViewLayout::Transposed>`) provide $O(1)$, non-owning views annotated with `[[clang::lifetimebound]]`, avoiding matrix allocations when computing $X^T$ and $W^T$ during backpropagation. Both `Matrix` and `MatrixView` satisfy the `MatrixLike` concept.

#### Usage Example

```cpp
// Initialize from a flat row-major initializer list
Matrix<double> A(Shape{.rows = 2, .cols = 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});

// Initialize with a constant fill value
Matrix<double> zeros(Shape{.rows = 3, .cols = 4}, 0.0);

// Instantiate with std::uint8_t (e.g., one-hot targets or masks)
Matrix<std::uint8_t> targets(Shape{.rows = 2, .cols = 2}, {1, 0, 0, 1});

```

#### Iterators and Element Access

Row/column iterators and element accessors are explicitly split into immutable (`const`) and mutable (`_mut`) methods implemented via `std::span` and C++23 `std::ranges::views` (`chunk`, `drop`, `stride`):

* **Immutable views:** `iter_rows() const`, `iter_cols() const`, `iter_row(std::int64_t) const`, `iter_col(std::int64_t) const`
* **Mutable views:** `iter_rows_mut()`, `iter_cols_mut()`, `iter_row_mut(std::int64_t)`, `iter_col_mut(std::int64_t)`
* **Element access:** `operator()(std::int64_t row_index, std::int64_t column_index)` (`const &` and `&`)

**Design Choice 1 — Explicit `_mut` naming instead of `const` overloading:** Splitting mutable and immutable iterators avoids hiding mutability behind expression constness, making write intent explicit at every call site.

**Design Choice 2 — Signed 64-bit indices (`std::int64_t`):** Using unsigned indices (`std::size_t` / `std::uint64_t`) causes negative values passed by mistake to silently wrap around into large positive integers before bounds checks run. Using `std::int64_t` with `check_bounds` (via `std::cmp_greater_equal`) catches both negative indices and upper-bound violations immediately, throwing `std::out_of_range` in accordance with [C++ Core Guideline ES.106](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#es106-dont-try-to-avoid-negative-values-by-using-unsigned).

### 2. In-Place Linear Algebra & Neural Network (`src/layer.hpp`, `src/sequential.hpp`, `src/loss.hpp`)

* **Zero-Allocation Training Loop:** `DenseLayer<T>` and `ActivationLayer<Act, T>` (`ReLULayer`, `SigmoidLayer`) inherit from the abstract base class `Layer<T>` and pre-allocate all forward/backward buffers (`output_`, `input_cache_`, `grad_input_`, `grad_weights_`, `grad_bias_`) at construction. In-place `mat_mul` and `zip_with_and_mut` overwrite those buffers without dynamic allocations.
* **Weight Initialization & Variadic `Sequential`:** `Sequential<T, RANDOM_SEED>` owns layers via `std::vector<std::unique_ptr<Layer<T>>>`, initializes `DenseLayer` weights with deterministic Xavier/Glorot uniform sampling (`std::mt19937`), validates adjacent layer dimensions once at construction via `std::views::pairwise`, and traverses layers forward and in reverse (`std::views::reverse`) during backpropagation.
* **Numerically Stable Loss (`SoftmaxCrossEntropy<T>`):** Accepts `MatrixLike` `logits` and one-hot `targets`, subtracts the row-wise maximum logit $m_i$ before exponentiation to prevent overflow, and computes the mean cross-entropy loss together with the fused gradient $G_2 = (P - Y) / B$.

### 3. Zero-Copy CSV Deserializer (`src/csv_deserialization.hpp`, `src/dataframe.hpp`)

* **Path & Schema Validation:** Validates `DATASET_PATH` via `std::filesystem` and verifies the exact 19-column UCI header against a compile-time `constexpr std::array<std::string_view, 19>` using lazy `std::views::split` + `std::ranges::equal`.
* **Strict Field Parsing:** Tokenizes each moved line (`std::string&&`) with `std::views::split(',')` and `std::string_view` (`trim_sv`), parsing the 16 continuous/binary sensor columns and target with `std::from_chars` + `std::isfinite` and strongly typed discrete enums (`ParsedDiscreteLevel`), logging per-row field errors (`row_number`, `fields_errors`).

---

## Current Project Status

* **Completed:**
* Generic `Matrix<T>`, non-owning `MatrixView` / `TransposedView`, `Numeric` and `MatrixLike` concepts, and in-place matrix operations compatible with `libstdc++ >= 13`.
* Polymorphic `Layer<T>` hierarchy, `DenseLayer<T>`, `ActivationLayer<Act, T>`, variadic `Sequential<T, RANDOM_SEED>`, and numerically stable `SoftmaxCrossEntropy<T>`.
* Zero-copy CSV deserializer (`UciDataCsvRecord`, `UciDataFrame`) with strict `std::from_chars` validation and batch slicing.
* Architectural and exception-handling unit tests in `tests/library_test.cpp`.


* **Not Included in Current Snapshot:**
* Deterministic stratified 70/15/15 train/validation/test split and training-only `Standardizer` for features `0..13` (required to prevent feature-scale saturation / dying ReLUs on raw sensor magnitudes).
* CLI flag parsing (`--data`, `--learning-rate`, `--epochs`, `--seed`), finite-difference gradient check tests, `pybind11` Python bindings, and PyTorch forward comparison.



---

## Dataset Attribution & Limitations

* **Dataset:** [Room Occupancy Estimation](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) (UCI Machine Learning Repository), Adarsh Pal Singh and Sachin Chaudhari, DOI: [10.24432/C5P605](https://doi.org/10.24432/C5P605), licensed under **CC BY 4.0**.
* **Limitations:** Sensor observations are sampled approximately every 30 seconds, so adjacent rows are strongly temporally correlated; a random stratified split can therefore yield optimistic accuracy estimates compared to a strictly temporal split. Furthermore, four days of measurements in a single controlled room do not generalize to arbitrary building layouts or occupancy patterns.
