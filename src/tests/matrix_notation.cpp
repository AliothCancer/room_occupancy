#include "matrix.hpp"
#include <cstdint>

int main(){
    Matrix<2,3, uint64_t> m1({
        1,4,5,
        1,1,1,
    });

    Matrix<3,2, uint64_t> m2({
        1,2,
        1,2,
        1,2,
    });

    Matrix<2,1, double> me({4.0, 3.0});
    Matrix<2,1, uint8_t> me_int({4, 3});
    auto me3 = element_wise_add(me, me_int);

    // Equal expression
    Matrix<1,1, uint8_t> me2(4.0);
    Matrix<1,1, double> me2_1(4.0);



}
