To achieve **polymorphic behavior** with **static dispatch**, you should avoid traditional OOP (virtual functions/inheritance) and instead use **C++ Templates and Type Erasure (or CRTP)**.

Since you want "polymorphic" behavior (a list of different layers) but "static" dispatch (no vtable overhead), the standard approach is to use **`std::variant`** or a **Template Wrapper**.

Here is a clean, production-ready way to implement this.

### 1. The Core Components
First, we define our specific Layer types. Each layer must satisfy a common "concept" (an interface).

```cpp
#include <iostream>
#include <vector>
#include <variant>
#include <memory>

// Mock of your existing Matrix class
template<size_t ROWS, size_t COLS, typename T>
struct Matrix {
    static constexpr size_t rows = ROWS;
    static constexpr size_t cols = COLS;
    T data[ROWS * COLS];
};

// --- Layer Definitions ---

// 1. Dense Layer
template<size_t IN, size_t OUT, typename T>
struct DenseLayer {
    Matrix<OUT, IN, T> weights;

    void forward(const Matrix<IN, 1, T>& input) {
        std::cout << "Forwarding through Dense Layer (" << IN << " -> " << OUT << ")\n";
    }
};

// 2. Activation Layer
template<size_t SIZE, typename T>
struct ActivationLayer {
    void forward(const Matrix<SIZE, 1, T>& input) {
        std::cout << "Forwarding through Activation Layer\n";
    }
};
```

### 2. The Static Polymorphism approach
To store these different types in a single container (like a `std::vector`), you have two main options:

#### Option A: `std::variant` (Recommended for Performance)
This is the "Modern C++" way to do static polymorphism. It stores the types in a fixed set and avoids heap allocation for every layer.

```cpp
// Define the types allowed in our network
using Layer = std::variant<
    DenseLayer<10, 20, float>,
    DenseLayer<20, 5, float>,
    ActivationLayer<5, float>
>;

int main() {
    // A collection of different layers
    std::vector<Layer> network;

    network.push_back(DenseLayer<10, 20, float>{});
    network.push_back(ActivationLayer<20, float>{}); // Note: Sizes must match
    network.push_back(DenseLayer<20, 5, float>{});

    // The "Visitor" pattern handles the static dispatch
    for (auto& layer : network) {
        std::visit([](auto&& l) {
            // This is called at compile-time for each specific type
            // We can use 'if constexpr' if we need shared logic
            l.forward(Matrix<10, 1, float>{});
        }, layer);
    }
}
```

#### Option B: The "Type Erasure" Wrapper (The `std::function` style)
If you want a cleaner API where you don't have to list every single layer type in a variant, you can use a wrapper. This is slightly slower than `variant` but more flexible.

```cpp
template<typename T>
class LayerWrapper {
public:
    LayerWrapper(T&& layer) : layer_(std::forward<T>(layer)) {}

    void forward(const Matrix<10, 1, float>& input) {
        layer_.forward(input);
    }

private:
    // This works if they share a signature.
    // If signatures differ (like different Matrix sizes),
    // you'd need a more complex internal structure.
    std::function<void(const Matrix<10, 1, float>&)> layer_;
};
```
