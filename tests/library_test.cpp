#include "layer.hpp"
#include "local_utils.hpp"
#include "loss.hpp"
#include "matrix.hpp"
#include "sequential.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void test_matrix_exceptions() {
  std::cout << "[Test 1/3] Matrix exceptions\n";

  // Small matrices (at most 6 elements)
  Matrix<double> A(Shape{.rows = 2, .cols = 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  Matrix<uint8_t> B(Shape{.rows = 2, .cols = 2}, std::vector<uint8_t>{1, 0, 0, 1});
  Matrix<double> C(Shape{.rows = 2, .cols = 2}, 0.0);

  // 1. Out-of-range indexing (negative and upper bound)
  bool caught_neg = false;
  try {
    (void)A(-1, 0);
  } catch (const std::out_of_range &e) {
    caught_neg = true;
    std::cout << "  [OK] Negative index: " << e.what() << '\n';
  }
  assert(caught_neg);

  bool caught_oob = false;
  try {
    (void)A(2, 0);
  } catch (const std::out_of_range &e) {
    caught_oob = true;
    std::cout << "  [OK] Upper bound index: " << e.what() << '\n';
  }
  assert(caught_oob);

  // 2. Incompatible inner dimensions in mat_mul (2x3 * 2x2)
  bool caught_matmul = false;
  try {
    mat_mul(C, A, B);
  } catch (const std::invalid_argument &e) {
    caught_matmul = true;
    std::cout << "  [OK] mat_mul mismatch: " << e.what() << '\n';
  }
  assert(caught_matmul);

  // 3. Incompatible shapes in zip_with (2x3 vs 2x2)
  bool caught_zip = false;
  try {
    zip_with_and_mut(C, A, B, std::plus<>{});
  } catch (const std::invalid_argument &e) {
    caught_zip = true;
    std::cout << "  [OK] zip_with mismatch: " << e.what() << '\n';
  }
  assert(caught_zip);
}

void test_sequential_exceptions() {
  std::cout << "\n[Test 2/3] Sequential exceptions\n";

  // 1. Null layer pointer in constructor
  bool caught_null = false;
  try {
    std::unique_ptr<DenseLayer<double>> null_layer;
    Sequential<double> net(std::move(null_layer));
  } catch (const std::invalid_argument &e) {
    caught_null = true;
    std::cout << "  [OK] Null layer: " << e.what() << '\n';
  }
  assert(caught_null);

  // 2. Incompatible shapes between adjacent layers in constructor
  bool caught_wiring = false;
  try {
    Sequential<double> net(std::make_unique<DenseLayer<double>>(
                               "Dense1", Shape{.rows = 2, .cols = 3}, 4),
                           std::make_unique<DenseLayer<double>>(
                               "Dense2", Shape{.rows = 2, .cols = 5}, 2));
  } catch (const std::invalid_argument &e) {
    caught_wiring = true;
    std::cout << "  [OK] Layer wiring mismatch: " << e.what() << '\n';
  }
  assert(caught_wiring);

  // Valid small network: (2x3) -> Dense(4) -> ReLU -> Dense(2)
  Sequential<double> net(
      std::make_unique<DenseLayer<double>>("Dense1",
                                           Shape{.rows = 2, .cols = 3}, 4),
      std::make_unique<ReLULayer>("ReLU1", Shape{.rows = 2, .cols = 4}),
      std::make_unique<DenseLayer<double>>("Dense2",
                                           Shape{.rows = 2, .cols = 4}, 2));

  // 3. Wrong input shape in forward()
  bool caught_forward = false;
  try {
    Matrix<double> wrong_input(Shape{.rows = 2, .cols = 5}, 1.0);
    (void)net.forward(wrong_input);
  } catch (const std::invalid_argument &e) {
    caught_forward = true;
    std::cout << "  [OK] forward() mismatch: " << e.what() << '\n';
  }
  assert(caught_forward);

  // 4. Wrong gradient shape in backward()
  bool caught_backward = false;
  try {
    Matrix<double> wrong_grad(Shape{.rows = 2, .cols = 3}, 1.0);
    (void)net.backward(wrong_grad);
  } catch (const std::invalid_argument &e) {
    caught_backward = true;
    std::cout << "  [OK] backward() mismatch: " << e.what() << '\n';
  }
  assert(caught_backward);
}

void test_stable_softmax() {
  std::cout << "\n[Test 3/3] Stable Softmax\n";

  SoftmaxCrossEntropy<double> criterion(1, 2);
  Matrix<double> logits(Shape{.rows = 1, .cols = 2}, {1000.0, 1001.0});
  const Matrix<double> labels(Shape{.rows=1,.cols=2},{1., 0.});

  const double loss = criterion.forward_and_grad(logits, labels);
  const auto &probs = criterion.probabilities();

  assert(std::isfinite(loss));
  assert(std::abs(probs(0, 0) - 0.2689414214) < 1e-9);
  assert(std::abs(probs(0, 1) - 0.7310585786) < 1e-9);
  assert(std::abs((probs(0, 0) + probs(0, 1)) - 1.0) < 1e-12);

  std::cout << "  [OK] Logits (1000, 1001) -> probs=(" << probs(0, 0) << ", "
            << probs(0, 1) << "), loss=" << loss << '\n';
}

} // namespace

int main() {
  test_matrix_exceptions();
  test_sequential_exceptions();
  test_stable_softmax();
  std::cout << "\nAll 3 tests passed!\n";
  return 0;
}
