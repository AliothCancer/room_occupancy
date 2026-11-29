
// #include "dataframe.hpp"

#include "matrix.hpp"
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
  auto input = Matrix<12,2, double>({
      1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
      2.0, 4.0, 1.0, 8.0, 5.0, 3.0, 6.0, 9.0, 2.0, 7.0,  4.0,  1.0,
  });
  auto output = Matrix<12,1, double>({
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

  Matrix<2, 4, double> w1({
      0.1,
      .5,
      0.2,
      0.4,
      0.4,
      1.0,
      0.8,
      0.3,
  });
  Matrix<1, 4, double> b1({
      0.4,
      1.0,
      0.8,
      0.3,
  });

  Matrix<4, 2,double> w2({
      0.1,
      .5,
      0.2,
      0.4,
      0.4,
      1.0,
      0.8,
      0.3,
  });
  Matrix<1, 4, double> b2({
      0.4,
      1.0,
      0.8,
      0.3,
  });
  Matrix<4, 2, double> output_layer = w1.transpose();

  Matrix<12,4, double> z1(0.0);
  mat_mul(z1, input, w1, &b1);


  z1.print_rows();

  // input_layer.print_cols();
  // output_layer.print_cols();

  return 0;
}
