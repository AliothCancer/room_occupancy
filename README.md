# room_occupancy

A C++23 neural network library and room-occupancy detection project built from scratch using only the C++ standard library.

## Table of Contents

- [Disclaimer](#disclaimer)
- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Build and Run](#build-and-run)
  - [1. Compile (Debug & Release)](#1-compile-debug--release)
  - [2. Run Tests](#2-run-tests)
  - [3. Run the Application (Debug & Release)](#3-run-the-application-debug--release)
- [Library Overview](#library-overview)
  - [1. Generic Matrix & Layout-Parameterized Views (`src/matrix.hpp`)](#1-generic-matrix--layout-parameterized-views-srcmatrixhpp)
  - [2. CSV Deserializer & Dataset Loading (`src/csv_deserialization.hpp`, `src/dataframe.hpp`)](#2-csv-deserializer--dataset-loading-srccsv_deserializationhpp-srcdataframehpp)
  - [3. Linear Algebra & Neural Network (`src/layer.hpp`, `src/sequential.hpp`, `src/loss.hpp`)](#3-linear-algebra--neural-network-srclayerhpp-srcsequentialhpp-srclosshpp)
- [Current Project Status](#current-project-status)
- [Dataset Attribution & Limitations](#dataset-attribution--limitations)

---

## Disclaimer

This project is not complete, as development was concluded at an intermediate milestone. Nevertheless, you can build and run a working end-to-end demo of the progress achieved so far, which performs strict CSV deserialization and validation of the dataset followed by neural network training without feature normalization or stochastic batching.

## Repository Structure

```text
.
├── CMakeLists.txt
├── AI_USAGE.md
├── README.md
├── compile
├── compile_release
├── run
├── run_release
├── run_test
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

* **Compiler:** `clang++` (tested with Clang 18.1.3) with C++23 support (`-std=c++23`)
* **C++ Standard Library:** `libstdc++ >= 13` (GCC 13+ standard library, default on Ubuntu 24.04 LTS) or `libc++ >= 17`
* **Build System:** CMake >= 3.20 (with CTest)
* **Dependencies:** C++23 Standard Library only (no third-party C++ libraries)

## Build and Run

The project compiles with strict warning flags (`-Wall -Wextra -Wpedantic -Werror -Wdangling-else -Wreturn-local-addr -Wpessimizing-move -Wredundant-move`) and provides helper shell scripts in the repository root for building, testing, and running in both Debug and Release modes.

### 1. Compile (Debug & Release)

* **Development / Debug build (`./compile`):** default configuration (`-g`, `-O0`, runtime `assert` checks enabled); compiles both `ro_app` and `verify_tests`:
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

---

## Library Overview

### 1. Generic Matrix & Layout-Parameterized Views (`src/matrix.hpp`)

```cpp
// Instantiate owning Matrix<T> across different Numeric types (avoiding duplication thanks to template parameters)
Matrix<double> X(Shape{.rows = 2, .cols = 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
Matrix<double> W(Shape{.rows = 2, .cols = 3}, {0.5, 1.0, -1.0, 2.0, 0.0, 1.0});
Matrix<std::uint8_t> masks(Shape{.rows = 2, .cols = 3},
                           std::vector<std::uint8_t>{1, 0, 1, 0, 1, 1});

// Borrowed non-owning views parameterized by ViewLayout (avoiding duplication across Normal/Transposed layouts)
MatrixView<double, ViewLayout::Normal> X_view = X.view();
TransposedView<double> W_T = W.transposed_view(); // alias for MatrixView<double, ViewLayout::Transposed>

// mat_mul works seamlessly across owned Matrix and borrowed MatrixView types via the MatrixLike concept
Matrix<double> out(Shape{.rows = 2, .cols = 2}, 0.0);
mat_mul(out, X_view, W_T);

```

### 2. CSV Deserializer & Dataset Loading (`src/csv_deserialization.hpp`, `src/dataframe.hpp`)

```cpp
constexpr std::uint64_t ROWS = 10129;
constexpr std::uint64_t COLS = 16;
constexpr std::uint64_t batch_size = 32;

// Validates DATASET_PATH, enforces the 19-column UCI schema via std::from_chars, and packs batches
std::string dataset_path = get_dataset_path();
UciDataFrame<ROWS, COLS> df(std::move(dataset_path), batch_size);

```

### 3. Linear Algebra & Neural Network (`src/layer.hpp`, `src/sequential.hpp`, `src/loss.hpp`)

#### Network & Loss Initialization

```cpp
constexpr std::uint64_t epochs = 500;
constexpr double learning_rate = 0.05;
constexpr std::uint32_t RANDOM_SEED = 42;

// Validates adjacent layer shapes once at construction and initializes Dense weights with Xavier uniform
Sequential<double, RANDOM_SEED> net(
    std::make_unique<DenseLayer<double>>(
        "Dense1", Shape{.rows = batch_size, .cols = 16}, 8),
    std::make_unique<ReLULayer>(
        "Relu1", Shape{.rows = batch_size, .cols = 8}),
    std::make_unique<DenseLayer<double>>(
        "Dense2", Shape{.rows = batch_size, .cols = 8}, 2));

// Fuses max-shifted stable softmax with cross-entropy gradient (P - Y) / B
SoftmaxCrossEntropy<double> cost(batch_size, 2);

```

#### Training Loop

```cpp
for (std::uint64_t epoch = 0; epoch < epochs; ++epoch) {
  double epoch_loss = 0.0;
  std::uint64_t num_batches = 0;

  for (const auto &[feat_batch, output_batch] :
       std::views::zip(df.batches_of_features, df.batches_of_output)) {
    const auto &logits = net.forward(feat_batch);
    epoch_loss += cost.forward_and_grad(logits, output_batch);
    net.backward(cost.grad_logits()); // traverses layers in reverse via std::views::reverse
    net.update(learning_rate);
    ++num_batches;
  }

  if (epoch % 50 == 0 || epoch == epochs - 1) {
    std::cout << "Epoch " << epoch
              << " | loss: " << (epoch_loss / static_cast<double>(num_batches))
              << '\n';
  }
}

```

---

## Current Project Status

* **Completed (Included in Demo):**
* Generic `Matrix<T>`, layout-parameterized `MatrixView<T, Layout>` / `TransposedView<T>`, `Numeric` and `MatrixLike` concepts, and in-place matrix operations compatible with `libstdc++ >= 13`.
* Polymorphic `Layer<T>` hierarchy, `DenseLayer<T>`, `ActivationLayer<Act, T>`, variadic `Sequential<T, RANDOM_SEED>`, and numerically stable `SoftmaxCrossEntropy<T>`.
* CSV deserializer (`UciDataCsvRecord`, `UciDataFrame`) with strict `std::from_chars` validation and batch packing.
* End-to-end training demo on unnormalized features without stochastic batch shuffling (`src/main.cpp`).
* Architectural and exception-handling unit tests in `tests/library_test.cpp`.


* **Not Included in Current Snapshot:**
* Deterministic stratified 70/15/15 train/validation/test split, stochastic mini-batch shuffling, and training-only `Standardizer` for features `0..13` (required to prevent feature-scale saturation / dying ReLUs on raw sensor magnitudes).
* CLI flag parsing (`--data`, `--learning-rate`, `--epochs`, `--seed`), finite-difference gradient check tests, `pybind11` Python bindings, and PyTorch forward comparison.



---

## Dataset Attribution & Limitations

* **Dataset:** [Room Occupancy Estimation](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) (UCI Machine Learning Repository), Adarsh Pal Singh and Sachin Chaudhari, DOI: [10.24432/C5P605](https://doi.org/10.24432/C5P605), licensed under **CC BY 4.0**.
* **Limitations:** Sensor observations are sampled approximately every 30 seconds, so adjacent rows are strongly temporally correlated; a random stratified split can therefore yield optimistic accuracy estimates compared to a strictly temporal split. Furthermore, four days of measurements in a single controlled room do not generalize to arbitrary building layouts or occupancy patterns.

```
