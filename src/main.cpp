
// #include "dataframe.hpp"

#include "local_utils.hpp"
#include "matrix.hpp"

#include <tuple>
#include <vector>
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

  // TOY NN 2 -> 4 -> 2
  auto input = Matrix<double>(Shape(12,2),{
      1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
      2.0, 4.0, 1.0, 8.0, 5.0, 3.0, 6.0, 9.0, 2.0, 7.0,  4.0,  1.0,
  });
  auto output = Matrix<double>(Shape(12,1),{
      1.0,
      0.0,
      1.0,
      0.0,
      1.0,
      0.0,
      1.0,
      0.0,
      1.0,
      0.0,
      1.0,
      0.0,
  });

  Matrix<double> w1(Shape(2, 4),{
      0.1,
      .5,
      0.2,
      0.4,
      0.4,
      1.0,
      0.8,
      0.3,
  });
  Matrix<double> b1(Shape(1, 4),{
      0.4,
      1.0,
      0.8,
      0.3,
  });

  Matrix<double> w2(Shape(1, 4),{
      0.1,
      .5,
      0.2,
      0.4,
      0.4,
      1.0,
      0.8,
      0.3,
  });
  Matrix<double> b2(Shape(1, 4),{
      0.4,
      1.0,
      0.8,
      0.3,
  });
  Matrix<double> output_layer = w1.transpose();

  Matrix<double> z1(Shape(12,4) , std::vector<double>(0.0));
  mat_mul(z1, input, w1, &b1);


  z1.print_rows();

  // input_layer.print_cols();
  // output_layer.print_cols();




  //const auto& logits = std::get<Matrix<double>>(out);
  //logits.print_rows();
  return 0;
}
