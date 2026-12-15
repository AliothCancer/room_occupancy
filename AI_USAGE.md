# AI Usage Disclosure

This document records how generative AI tools (Google Gemini) were used during the development of the `room_occupancy` project and how all AI-assisted outputs were verified and validated.

## 1. Areas of AI Assistance

* **C++23 Language Features, Concepts, and STL Ranges:**
  * Explanations and syntax examples for C++20/23 concepts (`Numeric`, `MatrixLike`), variadic template fold expressions (used in `Sequential`'s constructor), and `std::span` / `std::ranges::views` pipelines (`chunk`, `drop`, `stride`, `reverse`, `pairwise`, `split`, `std::ranges::fold_left`).
  * Clarification of keyword semantics and compile-time vs. runtime evaluation (`constexpr`, `consteval`, `noexcept`, `[[nodiscard]]`, `[[clang::lifetimebound]]`), signed 64-bit indexing (`std::int64_t` with `std::cmp_greater_equal` per C++ Core Guideline ES.106), and base-to-derived constructor forwarding (`Layer<T>`).
* **Architecture, Memory Ownership, and Linear Algebra:**
  * Design discussions on non-owning matrix views (`MatrixView<T, Layout>`, `TransposedView<T>`) versus non-rebindable C++ references, RAII polymorphic ownership (`std::unique_ptr<Layer<T>>`), and pre-allocated buffers for zero-allocation forward/backward passes (`mat_mul`, `zip_with_and_mut`).
  * Implementation assistance for deterministic Xavier/Glorot uniform weight initialization (`std::mt19937`) and numerically stable `SoftmaxCrossEntropy<T>` using row-wise maximum logit subtraction.
* **CSV Deserialization and Input Validation:**
  * Assistance with `std::filesystem` environment path validation (`DATASET_PATH`), compile-time header verification against `CSV_HEADERS`, and zero-copy line tokenization (`std::string_view`, `std::from_chars`).
* **Build System and Compiler Diagnostics:**
  * Configuring `CMakeLists.txt` with strict warning flags (`-Wall -Wextra -Wpedantic -Werror -Wdangling-else -Wreturn-local-addr -Wpessimizing-move -Wredundant-move` and MSVC `/W4 /WX`), `clang-tidy` checks, C++23 standard library capability checks (`__cpp_lib_ranges_to_container`), parallel builds (`--parallel`), and Precompiled Headers (`target_precompile_headers`).
* **Testing and Documentation:**
  * Structuring the handwritten test suite in `tests/verify_architecture.cpp` and drafting/formatting `README.md` and `AI_USAGE.md`.

## 2. Human Verification and Validation

All code snippets, explanations, and configuration changes suggested by AI were manually reviewed, adapted to project conventions, and validated through the following checks:

* **Manual Code Review and Static Analysis:**
  * Every generated snippet was inspected line-by-line to enforce project invariants (explicit `_mut` vs. `const` view separation, deleted implicit copy constructors on `Matrix<T>`, RAII resource management, and const-correctness).
  * Compiled with `clang++ -std=c++23` under `-Werror` and strict lifetime/move warning flags alongside `clangd`/`clang-tidy` linting across both Debug (`-O0 -g`) and Release (`-O2 -DNDEBUG`) targets with zero warnings.
* **Automated Mathematical and Architectural Tests (`tests/verify_architecture.cpp` via CTest):**
  * *Matrix Operations, Bounds, and Generic Reuse:* Verified `mat_mul` (with `TransposedView` and bias broadcasting) against hand-computed reference values within `1e-12`, confirmed `std::out_of_range` throws on negative and out-of-bounds indices, verified move semantics, and tested `Matrix<T>` instantiation with both `double` and `std::uint8_t`.
  * *Numerical Stability:* Tested `SoftmaxCrossEntropy` on extreme logits `(1000.0, 1001.0)`, verifying finite loss, probabilities matching analytical expectations `(0.2689414214, 0.7310585786)` within `1e-9`, unit probability sum within `1e-12`, and `std::invalid_argument` on out-of-range labels.
  * *Finite-Difference Gradient Check and Toy Convergence:* Verified analytical backpropagation gradients against centered numerical finite differences ($\varepsilon = 10^{-6}$) on $(W_1)_{0,0}$ and $(W_2)_{0,0}$ (relative error $< 10^{-4}$), validated `Sequential` adjacent-layer shape checking via `std::views::pairwise`, and verified training convergence ($\ge 11/12$ accuracy) on the 12-observation 2–4–2 toy dataset.
  * *CSV Deserializer Validation:* Verified exact 19-column UCI header matching, rejection of invalid headers, valid row parsing, and per-field error logging on malformed rows.
