#ifndef RO_ACTIVATIONS
#define RO_ACTIVATIONS

#include <cmath>
#include <concepts>

namespace activations {
template <class Act, class T>
concept ActivationFunc = requires(T x) {
  { Act::forward(x) } -> std::convertible_to<T>;
  { Act::backward(x) } -> std::convertible_to<T>;
};

struct Identity {
  template <class T> static constexpr T forward(T x) noexcept { return x; }
  template <class T> static constexpr T backward(T /*x*/) noexcept {
    return T{1};
  }
};

struct ReLu {
  template <class T> static constexpr T forward(T x) noexcept {
    return x > T{0} ? x : T{0};
  }
  template <class T> static constexpr T backward(T x) noexcept {
    return x > T{0} ? T{1} : T{0};
  }
};

struct Sigmoid {
  template <class T> static T forward(T x) noexcept {
    return T{1} / (T{1} + std::exp(-x));
  }
  template <class T> static T backward_from_output(T y) noexcept {
    return y * (T{1} - y);
  }
  template <class T> static T backward(T x) noexcept {
    T y = forward(x);
    return backward_from_output(y);
  }
};

} // namespace activations

#endif
