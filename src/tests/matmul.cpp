#include "matrix.hpp"
#include <cassert>
#include <cstdint>
#include <iostream>

int main() {

  Matrix<2, 3, uint64_t> m1({
      1,
      4,
      5,
      1,
      1,
      1,
  });

  Matrix<3, 2, uint64_t> m2({
      1,
      2,
      1,
      2,
      1,
      2,
  });
  std::cout << "\nm1= \t\n";
  m1.print_rows();

  std::cout << "\nm2= \t\n";
  m2.print_rows();

  //     auto m3 = mat_mul(m1, m2);
  //     std::cout << "\nm3= \t\n";
  //     m3.print_rows();
  //
  //     Matrix<2,2> m3_exp({
  //         10,20,
  //         3,6,
  //     });

  // assert(m3 == m3_exp);

  //     std::cout << "\nme= \t\n";
  //     Matrix<2,1> me({4.0, 3.0});
  //     me.print_rows();
  //
  //     std::cout << "\nme2= \t\n";
  //     Matrix<1,1> me2(4.0);
  //     me2.print_rows();
  //
  //     std::cout << "\nme3= \t\n";
  //     auto me3 = mat_mul(me, me2);
  //     me3.print_rows();

  return 0;
}
