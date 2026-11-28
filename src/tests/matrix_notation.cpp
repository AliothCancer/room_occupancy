#include "matrix.hpp"
#include <array>

int main(){
    Matrix<2,3> m1({
        1,4,5,
        1,1,1,
    });

    Matrix<3,2> m2({
        1,2,
        1,2,
        1,2,
    });

    Matrix<2,1> me({4.0, 3.0});

    // Equal expression
    Matrix<1,1> me2(std::array{4.0});
    Matrix<1,1> me2_1(4.0);

    auto me3 = mat_mul(me, me2);


}
