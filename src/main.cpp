
// #include "dataframe.hpp"

#include "matrix.hpp"
//#include <array>
//#include <cstdint>
//#include <iostream>
//#include <ranges>
//#include <utility>
//#include <vector>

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

  // TODO!! NEED TO TEST MATMUL
  Matrix<2,1> m2({
      1.5,
      2,
  });
  Matrix<3,2> m1({
      1,2,
      1,2.3,
      1,2,
  });


  auto m3 = mat_mul(m1, m2);


  // auto m7 = m3;
  m3.print_cols();
  //const auto &m4 = m3.transpose_view();
  //m4.print_cols();


  return 0;
}
