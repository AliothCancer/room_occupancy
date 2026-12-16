# room_occupancy

A C++23 neural network library and room-occupancy detection project built from scratch using only the C++ standard library.

## Table of Contents

- [Disclaimer](#disclaimer)
- [Prerequisites](#prerequisites)
- [Build and Run](#build-and-run)
  - [1. Compile (Debug & Release)](#1-compile-debug--release)
  - [2. Run Tests](#2-run-tests)
  - [3. Run the Application (Debug & Release)](#3-run-the-application-debug--release)
- [Main design decision](#main-design-decision)
  - [1. Generic Matrix & Layout-Parameterized Views (`src/matrix.hpp`)](#1-generic-matrix--layout-parameterized-views-srcmatrixhpp)
  - [2. CSV Deserializer & Dataset Loading (`src/csv_deserialization.hpp`, `src/dataframe.hpp`)](#2-csv-deserializer--dataset-loading-srccsv_deserializationhpp-srcdataframehpp)
  - [3. Linear Algebra & Neural Network (`src/layer.hpp`, `src/sequential.hpp`, `src/loss.hpp`)](#3-linear-algebra--neural-network-srclayerhpp-srcsequentialhpp-srclosshpp)
- [Current Project Status](#current-project-status)
- [Dataset Attribution & Limitations](#dataset-attribution--limitations)

---

## Disclaimer

This project is not complete, as development was concluded at an intermediate milestone. Nevertheless, you can build and run a working end-to-end demo of the progress achieved so far, which performs strict CSV deserialization and validation of the dataset followed by neural network training without feature normalization or stochastic batching.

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

## Main design decisions

### Numeric concept
A concept for constraining T inside `Matrix<T>`, so that `Matrix<std::string>` cannot compile.

### 1. Generic Matrix & Layout-Parameterized Views (`src/matrix.hpp`)
Main decisions:
1. **Views instead of copies**: All the matrices needed for forward and backward are owned by the layer, the propagation is made through either `const Matrix<T>&` or some `MatrixView` forwarded to the next/previous layer as method argument.
2. **Explicit borrowing for matrices**: Separated type for owned `Matrix<T>` and borrowed matrix `MatrixView<T, Layout>` (`Layout` is an enum called `LayoutView` with `Normal` and `Transposed` variants) through methods: `Matrix::view()` and `Matrix::transposed_view()`.
3. **No implicit copy**: `Matrix` has its copy and copy assign deleted, making implicit copies impossible, the only method providing the copy is `clone()` which is implemented just for showing the possible way, the actual neural net instance `Sequential` do not make use at all.
4. **Views are just wrappers**: `MatrixView<T, Layout>` is just a wrapper for `const Matrix<T> &` and based on comptime constexpr evaluation of `Layout` template parameter rewire the the columns and rows iterator method, which are 
5. **Unified interface for the different types of matrix through a concept** `MatrixLike`: the concept only exposes non mutable methods

### 2. Neural Net instance
1. **Layer sequence is specified through variadic arguments initialization**
2. **Propagation through references**: each layer get a reference of the output/input buffer from the adjacent layers which are behind the unique pointer 


### 3. Csv loading/parsing/deserialization
1. **Separated class for the record parsing,validation and error accumulation** `UciDataCsvRecord`: implemented using `ifstream`
2. **Data as batch (vector) of** `Matrix<T>`: Actually this choice is not optimal since the record should be randomized and batched, but for the milestone I chose to do directly the batching and setting the data as a `vector<Matrix<T>>`. (I would have opted for an `array<vector<double>>`.) 


---

## Current Project Status

### **Completed (Included in Demo):**
* Generic `Matrix<T>`, layout-parameterized `MatrixView<T, Layout>` / `TransposedView<T>`, `Numeric` and `MatrixLike` concepts, and in-place matrix operations compatible with `libstdc++ >= 13`.
* Polymorphic `Layer<T>` hierarchy, `DenseLayer<T>`, `ActivationLayer<Act, T>`, variadic `Sequential<T, RANDOM_SEED>`, and numerically stable `SoftmaxCrossEntropy<T>`.
* CSV deserializer (`UciDataCsvRecord`, `UciDataFrame`) with strict `std::from_chars` validation and batch packing.
* End-to-end training demo on unnormalized features without stochastic batch shuffling (`src/main.cpp`).
* Architectural and exception-handling unit tests in `tests/library_test.cpp`.


### **Not Included in Current Snapshot:**
* Deterministic stratified 70/15/15 train/validation/test split, stochastic mini-batch shuffling, and training-only `Standardizer` for features `0..13` (required to prevent feature-scale saturation / dying ReLUs on raw sensor magnitudes).
* CLI flag parsing (`--data`, `--learning-rate`, `--epochs`, `--seed`), finite-difference gradient check tests, `pybind11` Python bindings, and PyTorch forward comparison.



---

## Dataset Attribution & Limitations

* **Dataset:** [Room Occupancy Estimation](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) (UCI Machine Learning Repository), Adarsh Pal Singh and Sachin Chaudhari, DOI: [10.24432/C5P605](https://doi.org/10.24432/C5P605), licensed under **CC BY 4.0**.
* **Limitations:** Sensor observations are sampled approximately every 30 seconds, so adjacent rows are strongly temporally correlated; a random stratified split can therefore yield optimistic accuracy estimates compared to a strictly temporal split. Furthermore, four days of measurements in a single controlled room do not generalize to arbitrary building layouts or occupancy patterns.
