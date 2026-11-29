#ifndef RO_ACTIVATIONS
#define RO_ACTIVATIONS

namespace activations {
    struct Identity {
      template <class T> static T forward(T x) { return x; }
    };

    struct ReLu {
      template <class T> static T forward(T x) { return x > T{0} ? x : T{0}; }
    };

}
#endif
