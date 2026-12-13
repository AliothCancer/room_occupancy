
// #include "dataframe.hpp"

#include "layer.hpp"
#include "local_utils.hpp"
#include "matrix.hpp"
#include "sequential.hpp"

#include <cstdint>
#include <memory>
// #include <array>
// #include <cstdint>
// #include <iostream>
// #include <ranges>
// #include <utility>
// #include <vector>

int main() {
  // const std::size_t ROWS = 10129;
  // const std::size_t COLS = -16;
  // UciDataFrame<ROWS, COLS>
  // df("/home/giulio/Scrivania/room_occupancy/Occupancy_Estimation.csv");
  // Matrix<3,4> m(0.0);
  // for (auto [row_index,row]: std::views::enumerate(m.iter_rows_mut())){
  //     for (auto [col_index, el]: std::views::enumerate(row)){
  //          el = static_cast<double>(col_index + (row_index * m.cols()));
  //          std::cout << " row=" << row_index << " col=" << col_index << '\n';
  //     }
  // }
  // m.print_rows();
  // std::cout << "\n\n";
  // m.print_cols();

  constexpr std::uint64_t batch_size = 32;
  const uint64_t RANDOM_SEED =42;
  Sequential<double, RANDOM_SEED> net(
      std::make_unique<DenseLayer<double>>("Dense1", Shape{.rows = batch_size, .cols = 16}, 8),
      std::make_unique<ReLULayer>("Relu1",Shape{.rows = batch_size, .cols = 8}),
      std::make_unique<DenseLayer<double>>("Dense2",Shape{.rows = batch_size, .cols = 8}, 2),
      std::make_unique<SigmoidLayer>("Sigmoid", Shape{.rows= batch_size, .cols=2})
  );

  const Matrix<double>& logits = net.forward(Matrix<double>(Shape(32,16), 1.45));

  logits.print_rows();
  return 0;
}
