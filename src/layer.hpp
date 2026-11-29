#ifndef RO_LAYER
#define RO_LAYER

#include "matrix.hpp"
#include <cstdint>
template <std::uint64_t BATCH_SIZE, std::uint64_t INPUT_NODE,
          std::uint64_t OUTPUT_NODE, Numeric T>
class DenseLayer {
  Matrix<BATCH_SIZE, OUTPUT_NODE, T> z_cache;

  Matrix<INPUT_NODE, OUTPUT_NODE, T> weights;
  Matrix<1, OUTPUT_NODE, T> bias;

  Matrix<INPUT_NODE, OUTPUT_NODE, T> dif_weight;
  Matrix<1, OUTPUT_NODE, T> dif_bias;

};

#endif
