#import "@preview/touying:0.8.1": *
#import themes.university: *
#import "@preview/cetz:0.5.3"
#import "@preview/fletcher:0.6.0" as fletcher: edge, node
#import "@preview/numbly:0.1.0": numbly
#import "@preview/theorion:0.6.0": *
#import cosmos.clouds: *
#show: show-theorion
#import "@preview/codly:2.0.0" as codly
#show: codly.theme("github-light")
#show raw.where(block: true): codly.new

// cetz and fletcher bindings for touying
#let cetz-canvas = touying-reduce.with(cetz)
#let fletcher-diagram = touying-reduce.with(fletcher)

#show: university-theme.with(
  aspect-ratio: "16-9",
  // align: horizon,
  // config-common(handout: true),
  config-common(frozen-counters: (theorem-counter,)), // freeze theorem counter for animation
  config-info(
    title: [Room Occupancy project],
    subtitle: [],
    author: [Ortoleva Giulio],
    date: datetime.today(),
    institution: [],
    logo: emoji.school,
  ),
)

#set heading(numbering: numbly("{1}.", default: "1.1"))
#set text(size: 0.6em)

#title-slide()

== Outline <touying:hidden>

#components.adaptive-columns(outline(title: none, indent: 1em))

#set page(fill: rgb(235, 235, 235, 255))

== Disclaimer
Project was not completed, current milestone includes:
- Matrix implementation
- Layer implementation
- Random weight initialization
- Sequential implementation
- Csv file parsing and validation with direct deserialization to Matrix batches (non stochastic)


- A demo which shows the (non stochastic) batching, forward and backward propagation (this is the main executable).
- bash script to compile and run:
  - debug mode  : `./compile && ./run`
  - release mode: `./compile_release && ./run_release` (separate build folder)
- minimal set of tests with ctest:
  - Matrix bounds
  -

= Matrix implementation
== `Matrix` def
```cpp
template <Numeric T> class Matrix {
private:
  std::uint64_t rows_;
  std::uint64_t cols_;
  std::vector<T> values;
...
};
```
```cpp
template <class T>
concept Numeric = std::regular<T> && std::totally_ordered<T> &&
                  std::is_trivially_copyable_v<T> &&
                  requires(T a, T b) { // supports <,>,<=,>=,!=,==
                    { a + b } -> std::convertible_to<T>;
                    { a * b } -> std::convertible_to<T>;
                  };
```
regular = semiregular (copyable + default constructible) + equality comparable


#pagebreak()
Instanciation example:
```cpp
// with C-style array (size N is deduced from the array)
Matrix<double> from_array(
    Shape{.rows = 2, .cols = 3},
    {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});

// with vector (using std::uint8_t, e.g., discrete masks or one-hot targets)
Matrix<std::uint8_t> masks(
    Shape{.rows = 2, .cols = 3},
    std::vector<std::uint8_t>{1, 0, 1, 0, 1, 1}
);

// with init value
Matrix<double> zeros(Shape{.rows = 3, .cols = 4}, 0.0);

// with random generator (Xavier/Glorot uniform U(-a, a))
std::mt19937 rng{42};
Matrix<double> weights(Shape{.rows = 16, .cols = 8}, rng);
```
Note: random constructor requires `std::floating_point<T>` (cannot be instantiated with `std::uint8_t`).


== No implicit copies
```cpp
...
public:
  Matrix(const Matrix &) = delete;
  Matrix &operator=(const Matrix &) = delete;
  ...
```
Deletion of:
- copy constructor
- copy assign operator


== Explicit mutable methods
Note: instead of overloading methods
```cpp
auto iter_rows() const {
  return std::span<const T>{this->values} | std::views::chunk(cols_);
}

auto iter_rows_mut() {
  return std::span<T>{this->values} | std::views::chunk(cols_);
}
```
#pagebreak()
Usage:
```cpp
for (auto [dst, lhs, rhs] :
     std::views::zip(
         out.iter_rows_mut() | std::views::join,
         a.iter_rows() | std::views::join,
         b.iter_rows() | std::views::join)
) {
  dst = static_cast<R>(op(lhs, rhs));
}
```
\
Note: Taken from `matrix.hpp` inside:

`zip_with_and_mut(
  Matrix<R> &out,
  const A &a,
  const B &b,
  Op op
)`
#pagebreak()
- explicit copy is exposed as a method:
```cpp
Matrix clone() const {
  return Matrix(Shape(rows_, cols_), std::vector<T>(values));
}
```
- signed `std::int64_t` indices with `std::cmp_greater_equal` prevent silent wrap-around of negative indices (C++ Core Guideline ES.106)

== Views for transposition/normal

```cpp
template <Numeric T, ViewLayout Layout> class MatrixView {
  const Matrix<T> &mat;
public: ...
};
```
```cpp
enum class ViewLayout : std::uint8_t {
  Normal,
  Transposed,
};
```
Usage:
```cpp
Matrix<double> x(Shape{.rows = 2, .cols = 3}, 1.0);
Matrix<double> w(Shape{.rows = 4, .cols = 3}, 0.5);
Matrix<double> out(Shape{.rows = 2, .cols = 4}, 0.0);

// zero-copy transposed view: (2x3) * (3x4) -> (2x4)
mat_mul(out, x, w.transposed_view());
```
Note: `view()` and `transposed_view()` are annotated with `[[clang::lifetimebound]]` to catch dangling views at compile time.

== `MatrixView` def

- `ViewLayout` evaluated with `if constexpr` (zero runtime overhead):
```cpp
template <Numeric T, ViewLayout Layout> class MatrixView {
  const Matrix<T> &mat;
public:
  using value_type = T;
  explicit MatrixView(const Matrix<T> &m [[clang::lifetimebound]]) : mat(m) {}

   std::uint64_t rows() const noexcept {
    if constexpr (Layout == ViewLayout::Normal) { return mat.rows(); }
    else { return mat.cols(); }
  }
   auto iter_rows() const {
    if constexpr (Layout == ViewLayout::Normal) { return mat.iter_rows(); }
    else { return mat.iter_cols(); }
  }
   auto transposed_view() const noexcept {
    constexpr ViewLayout Flipped = (Layout == ViewLayout::Normal)
        ? ViewLayout::Transposed : ViewLayout::Normal;
    return MatrixView<T, Flipped>(mat);
  }
  ...
};
```
- `using TransposedView = MatrixView<T, ViewLayout::Transposed>;`

== `MatrixLike` concept
```cpp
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
```
- Exposes read-only interface only; verified via `static_assert` on `Matrix`, `MatrixView`, and `TransposedView` for both `double` and `std::uint8_t`.


== `mat_mul` implementation
- Avoid new allocations
- Avoid unnecessary duplicated loops:
  - To add bias, exposed using a raw pointer defaulted to `nullptr`
  - To apply the activation function, defaulted to `Identity`

    ```cpp

    template <
        class Act = activations::Identity,
        MatrixLike X,
        MatrixLike W,
        Numeric T,
        MatrixLike B = Matrix<T>>
      requires activations::ActivationFunc<Act, T> &&
               std::convertible_to<T, typename X::value_type> &&
               std::convertible_to<T, typename W::value_type> &&
               std::convertible_to<typename B::value_type, T>
    void mat_mul(
        Matrix<T> &z,
        const X &x,
        const W &w,
        const B *bias = nullptr)
    ```

= Layer implementation
== Hierarchy
#align(center, fletcher-diagram(
  node-stroke: .08em + rgb("#1e3a5f"),
  node-fill: rgb("#ffffff"),
  node-corner-radius: 4pt,
  spacing: (4.5em, 3.2em),
  node((0, 0), [`Layer<T>` \ #text(size: 0.8em)[abstract base (`name_`)]]),
  node((-1, 1), [`DenseLayer<T>` \ #text(size: 0.8em)[weights, bias, grads]]),
  node((1, 1), [`ActivationLayer<Act, T>` \ #text(size: 0.8em)[`ReLULayer`, `SigmoidLayer`]]),
  edge((-1, 1), (0, 0), "-|>"),
  edge((1, 1), (0, 0), "-|>"),
))
\
- `Layer<T>` owns `name_` (forwarded via base constructor initializer list)
- Virtual interface: `forward`, `backward`, `output`, `update`, `input_shape`, `init_weights`
- Managed polymorphically via `std::unique_ptr<Layer<T>>`

== Buffered Matrices
Note: every layer pre-allocates its buffers at construction (zero allocations in the training loop).

#cols(columns: (1fr, 1fr), gutter: 1.5em)[
  *`DenseLayer<T>`*
  ```cpp
  Matrix<T> weights_;      // in x out
  Matrix<T> bias_;         // 1 x out
  Matrix<T> output_;       // B x out
  Matrix<T> input_cache_;  // B x in
  Matrix<T> grad_input_;   // B x in
  Matrix<T> grad_weights_; // in x out
  Matrix<T> grad_bias_;    // 1 x out
  ```
][
  *`ActivationLayer<Act, T>`*
  ```cpp
  Matrix<T> output_;       // B x dim
  Matrix<T> input_cache_;  // B x dim
  Matrix<T> grad_input_;   // B x dim
  ```
  \
  - `init_weights(std::mt19937 &rng)` initializes `DenseLayer::weights_` with Xavier/Glorot uniform ($a = sqrt(6 / ("rows" + "cols"))$)
]

== Forward and Backward
```cpp
// DenseLayer::forward
mat_mul(output_, input, weights_, &bias_);

// DenseLayer::backward (zero-copy via transposed_view)
mat_mul(grad_weights_, input_cache_.transposed_view(), grad_output);
for (std::uint64_t j = 0; j < grad_output.cols(); ++j) {
  grad_bias_(0, j) = std::ranges::fold_left(
      grad_output.iter_col(static_cast<std::int64_t>(j)), T{}, std::plus<>{});
}
mat_mul(grad_input_, grad_output, weights_.transposed_view());

// DenseLayer::update (in-place)
zip_with_and_mut(weights_, weights_, grad_weights_,
                 [step](T w, T dw) { return w - step * dw; });
zip_with_and_mut(bias_, bias_, grad_bias_,
                 [step](T b, T db) { return b - step * db; });
```
- `forward` and `backward` catch `mat_mul` exceptions and rethrow `std::invalid_argument` enriched with `name()` (propagated up to `main`).

== Activation
From `src/activations.hpp` (`constexpr` / `noexcept` stateless policies):
#cols(columns: (1fr, 1fr), gutter: 1.5em)[
  ```cpp
  struct ReLu {
    template <class T>
    static constexpr T forward(T x) noexcept {
      return x > T{0} ? x : T{0};
    }
    template <class T>
    static constexpr T backward(T x) noexcept {
      return x > T{0} ? T{1} : T{0};
    }
  };
  ```
][
  ```cpp
  // Aliases in src/layer.hpp
  using ReLULayer =
      ActivationLayer<activations::ReLu, double>;
  using SigmoidLayer =
      ActivationLayer<activations::Sigmoid, double>;
  ```
  - `Identity`, `ReLu`, `Sigmoid` share the same interface
  - `backward` writes `grad_input_` in-place via `zip_with_and_mut`:
    `dout * Act::backward(x)`
  - `update()` is a no-op
]

= Sequential implementation
== Variadic Constructor & Ownership
```cpp
template <Numeric T = double, std::mt19937::result_type RANDOM_SEED = 42>
class Sequential {
  std::mt19937 rng_{RANDOM_SEED};
  std::vector<std::unique_ptr<Layer<T>>> layers_;
public:
  template <typename... Layers>
    requires(sizeof...(Layers) > 0 &&
             (std::derived_from<Layers, Layer<T>> && ...))
  explicit Sequential(std::unique_ptr<Layers>... layers) {
    if ((!layers || ...)) { throw std::invalid_argument("..."); }
    (layers_.push_back(std::move(layers)), ...);

    for (const auto &[prev, next] : layers_ | std::views::pairwise) {
      // validate prev->output() matches next->input_shape() once
    }
    for (auto &layer : layers_) {
      layer->init_weights(rng_); // deterministic shared RNG order
    }
  }
  ...
};
```

== Propagation & Loss
#align(center, fletcher-diagram(
  node-stroke: .08em + rgb("#1e3a5f"),
  node-fill: rgb("#ffffff"),
  node-corner-radius: 4pt,
  spacing: (3.0em, 2.8em),
  node((0, 0), [`Input` \ $B times 16$]),
  edge((0, 0), (1, 0), "-|>", `fwd`),
  node((1, 0), [`Dense1` \ $16 -> 8$]),
  edge((1, 0), (2, 0), "-|>", `fwd`),
  node((2, 0), [`ReLU1` \ $B times 8$]),
  edge((2, 0), (3, 0), "-|>", `fwd`),
  node((3, 0), [`Dense2` \ $8 -> 2$]),
  edge((3, 0), (4, 0), "-|>", `logits`),
  node((4, 0), [`SoftmaxCE` \ loss & grad]),
  node((3, 1), [`Dense2` \ `bwd`]),
  node((2, 1), [`ReLU1` \ `bwd`]),
  node((1, 1), [`Dense1` \ `bwd`]),
  edge((4, 0), (3, 1), "--|>", [$G_2$]),
  edge((3, 1), (2, 1), "--|>", `grad`),
  edge((2, 1), (1, 1), "--|>", `grad`),
))
\
- `forward` iterates layers sequentially; `backward` traverses via `std::views::reverse`.
- `SoftmaxCrossEntropy<T>` (`src/loss.hpp`) operates on raw logits (no trailing `SigmoidLayer`).

#pagebreak()
`SoftmaxCrossEntropy<T>` — numerical stability:
- Row-wise max shift prevents `std::exp` overflow (e.g., logits `(1000, 1001)`):
$ m_i = max_c Z_(i, c), quad P_(i, c) = exp(Z_(i, c) - m_i) / (sum_k exp(Z_(i, k) - m_i)) $
- Mean cross-entropy loss and fused gradient computed in one pass:
$ L = -1 / B sum_(i=1)^B sum_(c=1)^C Y_(i, c) log(P_(i, c)), quad G_2 = (P - Y) / B $
- Pre-allocated probability and gradient buffers; validates label bounds.

= csv parsing and validation
== Path & Header Validation
- `get_dataset_path()` checks `DATASET_PATH` with `std::filesystem::exists` and `is_regular_file` (using `std::error_code`).
- Compile-time schema in `src/csv_deserialization.hpp`:
```cpp
constexpr std::array<std::string_view, 19> CSV_HEADERS = {
    "Date", "Time", "S1_Temp", /* ... */ "S7_PIR", "Room_Occupancy_Count"
};
```
- `headers_matches()` validates the first line lazily via `std::views::split(',')` + `str_utils::trim_sv` + `std::ranges::equal` without temporary `std::string` allocations.

== Zero-Copy Row Parsing & Validation
- `UciDataCsvRecord` takes each line by rvalue reference (`std::string&& line`), splits with `std::views::split(',')`, and trims with `std::string_view`.
- Extracted inline helpers:
  - `parse_double_or_log`: uses `std::from_chars` + `std::isfinite`, falling back to `quiet_NaN()`.
  - `parse_discrete_level_or_log`: parses into strongly typed `enum class ParsedDiscreteLevel : std::uint8_t` with NaN sentinel.
- Malformed rows are not silently dropped: each record stores `row_number` and `std::vector<std::string> fields_errors` (`any_error()`).

== Batching into `UciDataFrame`
- Packs validated records into `std::vector<Matrix<T>>` (`batches_of_features`, `batches_of_output`).
- Note (milestone trade-off): packing directly into `std::vector<Matrix<T>>` is not ideal for later random shuffling and splitting compared to storing flat row vectors first.
- Portability note: avoided `std::ranges::to` in `matrix.hpp` and `dataframe.hpp` to compile with `clang++ 18.1.3` + `libstdc++-13` (Ubuntu 24.04 LTS).

= Demo, build & status
== Training Demo (`src/main.cpp`)
```cpp
Sequential<double, 42> net(
    std::make_unique<DenseLayer<double>>("Dense1", Shape{batch_size, 16}, 8),
    std::make_unique<ReLULayer>("Relu1", Shape{batch_size, 8}),
    std::make_unique<DenseLayer<double>>("Dense2", Shape{batch_size, 8}, 2));
SoftmaxCrossEntropy<double> cost(batch_size, 2);

for (std::uint64_t epoch = 0; epoch < epochs; ++epoch) {
  for (const auto &[feat_batch, output_batch] :
       std::views::zip(df.batches_of_features, df.batches_of_output)) {
    const auto &logits = net.forward(feat_batch);
    cost.forward_and_grad(logits, output_batch);
    net.backward(cost.grad_logits());
    net.update(learning_rate);
  }
}
```
Running it with the raw unnormalized sensor features cause *Dying ReLU* saturation (constant loss `~0.463786`).
#pagebreak()


```sh
>> 10129 % 32 # discarded records for non fitting batches size
17
[giulio@giulio-hp255g8notebookpc room_occupancy]$ echo $DATASET_PATH
Occupancy_Estimation_normalized.csv
[giulio@giulio-hp255g8notebookpc room_occupancy]$ time ./run_release
WARNING: 17 records have been discarded due to batch size of 32
Epoch 0 | loss: 0.109472
Epoch 100 | loss: 0.000533065
Epoch 200 | loss: 0.000224292
Epoch 300 | loss: 0.00013364
Epoch 400 | loss: 9.35656e-05
Epoch 499 | loss: 7.16015e-05

real	0m4,037s
user	0m4,012s
sys	0m0,010s
```

== Build, Warnings & Tests
#cols(columns: (1fr, 1fr), gutter: 1.5em)[
  *CMake & Compiler (`CMakeLists.txt`)*
  - `clang++ -std=c++23`, standard library only
  - Strict flags:
    - `-Wall -Wextra -Wpedantic -Werror`
    - `-Wdangling-else -Wreturn-local-addr`
    - `-Wpessimizing-move -Wredundant-move`
  - Helper scripts: `./compile`, `./compile_release` (`-O2 -DNDEBUG`), `./run`, `./run_release`, `./run_test`
][
  *Test Suite (`tests/library_test.cpp`)*
  - `mat_mul` with `TransposedView` & bias vs hand-computed values ($< 10^(-12)$)
  - Signed bounds checks (`std::out_of_range`), move semantics, `Matrix<std::uint8_t>`
  - `SoftmaxCrossEntropy` stability on `(1000.0, 1001.0)`
  - Centered finite-difference gradient check ($epsilon = 10^(-6)$) and `2-4-2` toy convergence
  - CSV header match & multi-field error logging
]

== Not Included in Current Snapshot
- Stratified `70/15/15` train/validation/test split and stochastic mini-batch shuffling
- Training-only `Standardizer` for features `0..13` (needed to avoid Dying ReLU)
- CLI flags (`--data`, `--learning-rate`, `--epochs`, `--seed`)
- `pybind11` Python bindings and PyTorch forward comparison
- Dataset limitation: temporal correlation between 30s samples from a single room leads to optimistic accuracy under random stratified splits
