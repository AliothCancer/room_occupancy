# Project 3 — Implementation Roadmap

---

## Checkpoint 1: Standard-Library Baseline (Small Network)

- **General & Software Quality Constraints**
  - Must use only C++ and the standard library (no third-party dependencies).
  - Must compile with one documented command (e.g., `c++ -O2 -Wall -Wextra -pedantic src/*.cpp -Iinclude -o toy_nn`).
  - Use plain functions or small concrete structs (no templates or class hierarchies yet).
  - Enforce RAII, Rule of Zero, `const`-correctness, input/dimension/finiteness validation, and nonzero exit codes on error.

- **Matrix (Concrete `double` Implementation)**
  - Must use a flat row-major `std::vector<double> data_` (`r * cols_ + c`).
  - Must reject zero dimensions on construction and incompatible dimensions before entering numerical loops.
  - impl:
    - [x] `Matrix(rows, cols, init_val)`: construct matrix filled with `0.0` or a supplied value.
    - [x] `rows()` / `cols()`: return row and column counts.
    - [x] `operator()(r, c)` (`const` & non-`const`): bounds-checked access via `r * cols_ + c`.
    - [ ] `matmul(A, B)`: matrix multiplication verifying `A.cols() == B.rows()`.
    - [ ] `transpose(A)`: return transposed matrix $(A^T)_{c,r} = A_{r,c}$.
    - [ ] `add_bias(A, b)`: add $m \times 1$ bias entry $b_r$ to every column in row $r$.
    - [ ] `hadamard(A, B)`: element-wise multiplication $C_{r,c} = A_{r,c} B_{r,c}$ for equal shapes.
    - [ ] `row_sums(A)`: return $m \times 1$ column matrix with $s_r = \sum_{c=0}^{n-1} A_{r,c}$.

- **Toy Dataset & Neural Network Math ($2 \to 4 \to 2$)**
  - Feature matrix $X$ must have shape $2 \times 12$ (features $\times$ observations).
  - impl:
    - [ ] `generate_toy_dataset()`: generate the 12 2D points in exact order (6 class-0, then 6 class-1).
    - [ ] `relu(Z)`: element-wise $\mathrm{ReLU}(a) = \max(0, a)$.
    - [ ] `softmax(Z)`: numerically stable softmax per observation column.
    - [ ] `cross_entropy_loss(P, y)`: compute average cross-entropy loss.
    - [ ] `forward_pass(...)`: compute $Z_1, H, Z_2, P$ for the $2 \to 4 \to 2$ network.
    - [ ] `backward_pass(...)`: compute analytical gradients $dW_1, db_1, dW_2, db_2$.
    - [ ] `finite_difference_grad(...)`: centered finite-difference check for $(W_1)_{0,0}$ and $(W_2)_{0,0}$.
    - [ ] `train_toy(...)`: full-batch gradient descent loop; print initial/final loss and all 12 predicted classes ($\ge 11/12$ correct).

- **Checkpoint 1 Handwritten Tests**
  - Maximum of 4 focused test cases returning nonzero exit code on failure.
  - impl:
    - [ ] `test_matrix()`: verify indexing, `matmul`, and dimension error handling.
    - [ ] `test_dense_forward()`: verify hand-computed $Wx + b = (0.5, -1.5, 1, 5)^T$.
    - [ ] `test_softmax_stability()`: verify logits $(1000, 1001)^T \to (0.2689414214, 0.7310585786)^T$ summing to $1$ within $10^{-12}$.
    - [ ] `test_gradient_check()`: verify analytical vs. numerical gradients on fixed test weights.

---

## Checkpoint 2: Generic & Polymorphic C++ Library

- **General & Build Constraints**
  - Refactor baseline into a reusable library; still no third-party numerical or NN libraries.
  - Throw exceptions for incompatible dimensions, invalid labels, non-finite values, prediction before fitting, and invalid training settings.
  - impl:
    - [ ] `CMakeLists.txt`: configure targets for the core library, toy executable, and handwritten tests.

- **`Matrix<T>` (Template Component)**
  - Must remain row-major and be instantiated/tested with at least two types (e.g., `double` for activations and `std::uint8_t` for ReLU masks).
  - impl:
    - [ ] `Matrix<T>`: generalize storage, indexing, `rows()`, and `cols()` across element types `T`.
    - [ ] `README.md`: document both instantiations and explain how the template prevents code duplication.

- **`Layer` (Abstract Base Class)**
  - Must provide a virtual destructor and pure virtual operations for polymorphic execution.
  - impl:
    - [ ] `virtual ~Layer() = default`: ensure safe polymorphic destruction.
    - [ ] `virtual Matrix<double> forward(const Matrix<double>& input, bool cache_for_backward) = 0`: forward pass (cache only when `cache_for_backward == true`).
    - [ ] `virtual Matrix<double> backward(const Matrix<double>& output_gradient) = 0`: backward pass returning input gradient.
    - [ ] `virtual void update(double learning_rate) = 0`: parameter update step.

- **`Dense` (Derived from `Layer`)**
  - Stores `weights`, `bias`, `weight_gradient`, `bias_gradient`, and `cached_input`.
  - impl:
    - [ ] `Dense(in_features, out_features, rng)`: initialize parameters and validate dimensions.
    - [ ] `forward(input, cache_for_backward)`: compute $WX + b$; store `input` only if caching is enabled.
    - [ ] `backward(output_gradient)`: compute parameter gradients and return $W^T G$.
    - [ ] `update(learning_rate)`: apply gradient descent step to `weights` and `bias`.

- **`ReLU` (Derived from `Layer`)**
  - Has no trainable parameters; stores positivity mask (`Matrix<std::uint8_t>`) or cached pre-activations.
  - impl:
    - [ ] `forward(input, cache_for_backward)`: apply element-wise $\max(0, x)$; record mask if caching is enabled.
    - [ ] `backward(output_gradient)`: zero out gradients where cached pre-activation $\le 0$.
    - [ ] `update(learning_rate)`: no-op.

- **`Sequential`**
  - Owns layers via `std::vector<std::unique_ptr<Layer>>`.
  - impl:
    - [ ] `add(std::unique_ptr<Layer> layer)`: append a layer to the sequence.
    - [ ] `forward(input, cache_for_backward)`: iterate layers from first to last.
    - [ ] `backward(output_gradient)`: iterate layers in reverse order.
    - [ ] `update(learning_rate)`: call `update` on every layer.

- **Checkpoint 2 Verification**
  - impl:
    - [ ] `verify_toy_equivalence()`: rerun Checkpoint 1 toy problem via `Sequential` and confirm identical predictions.
    - [ ] `verify_16_8_2_pass()`: run one forward + backward pass (no training) on the 2-column artificial batch; assert output shapes ($2 \times 2$), all 4 gradient shapes, and finiteness.

---

## Checkpoint 3: Real Data, Python Bindings & PyTorch Comparison

- **`Dataset` & CSV Loader**
  - Feature matrix $X$ has shape $16 \times N$; labels stored as `std::vector<std::size_t>` in `{0, 1}`; metadata stores original row numbers, dates, times, and original occupancy counts.
  - impl:
    - [ ] `load_occupancy_csv(filepath)`: parse with C++ stdlib only; validate 19-col header, non-empty Date/Time, 16 finite features, `{0,1}` PIRs (`S6_PIR`, `S7_PIR`), and target in `{0,1,2,3}` mapped to `{0,1}`; stop at first bad row and assert 10,129 valid rows.
    - [ ] `stratified_split(dataset, seed=42)`: use a single `std::mt19937 rng(42)`, shuffle class-0 indices then class-1 indices, and split $\lfloor 0.70 n_c \rfloor$ train / $\lfloor 0.15 n_c \rfloor$ val / remainder test.

- **`Standardizer`**
  - Must fit only on training data and transform columns 0–13 while leaving PIR columns 14–15 unchanged.
  - impl:
    - [ ] `fit(X_train)`: compute `mean` and `scale` vectors for the first 14 features.
    - [ ] `transform(X)`: return standardized copy without modifying fitted statistics.

- **Training Executable (`occupancy_train`) & CTest**
  - Must support CLI flags equivalent to `--data Occupancy_Estimation.csv --learning-rate 0.05 --epochs 500 --seed 42`.
  - impl:
    - [ ] `occupancy_train`: train fixed $16 \to 8 \to 2$ network for 500 epochs, monitor validation, evaluate test once, and print split counts, initial/final loss, accuracy, balanced accuracy, and confusion matrices.
    - [ ] `CTest integration`: register the 4 handwritten tests in `CMakeLists.txt` via `enable_testing()` and `add_test()`.

- **`pybind11` Module**
  - Python boundary must use conventional row-per-observation `(N, ...)` NumPy arrays and validate shapes, labels, fitted state, and finiteness.
  - impl:
    - [ ] `Standardizer.fit(X_train)` & `Standardizer.transform(X)`: accept/return `(N, 16)` arrays.
    - [ ] `Network.fit(X, y)`: accept standardized `(N, 16)` features and `(N,)` integer labels.
    - [ ] `Network.predict_logits(X)` & `Network.predict_proba(X)`: return `(N, 2)` arrays (class-0 in col 0, class-1 in col 1).
    - [ ] `Network.predict(X)`: return `(N,)` integer class labels.
    - [ ] Parameter accessors: expose read-only copies of $W_1, b_1, W_2, b_2$ with shapes `(8, 16)`, `(8,)`, `(2, 8)`, `(2,)`.

- **PyTorch Comparison & Documentation**
  - impl:
    - [ ] `compare_pytorch.py`: train C++ network via `pybind11`, copy $W_1, b_1, W_2, b_2$ into `float64` `torch.nn.Linear(16, 8)` + `ReLU` + `Linear(8, 2)`, evaluate first 8 test rows, and verify $d_{\max} < 10^{-8}$ for both logits and probabilities.
    - [ ] `README.md` & `AI_USAGE.md`: document build/test/run/Python commands, dependency versions, licenses, UCI citation, dataset limitation, and AI tool usage.
