= Cpp setup
- cpp version: c++23
- compiler: clang++
- lsp: clangd with -Wall, -Wextra, -Wpedantic for better linting
- more in the cmake file TODO!

= Matrix implementation
- implemented as a linear vector with a generic `T` for the intern numeric type
- show short definition code block
- This implementation does not allow implicit copy of the underlying vector achieved through deletion of the copy constructor method and the copy assign operator.
- `T` is also required to implement `Numeric` which is a concept that check some property of the type passed to the `Matrix` template argument TODO!
- show `Numeric` concept definition code block
- `TransposedMatrix` immutable wrapper over an existing `Matrix` which allow iteration of columns and rows over the transposed representation of the original `Matrix`. Interally it has a `const` reference to a `Matrix`, so it does not allocate a new `Matrix`, even though a copying `transpose` method and a moving `transpose` method are provided for `Matrix`.
- `MatrixLike` concept for common behavior between `Matrix` and `TransposedMatrix`.
- `mat_mul` (implemented for `Matrix` only due to mutability): take two `MatrixLike` const/immutable reference and assign each resulting value to the output `Matrix` which is taken as a mutable reference. Additionally, it has a `bias` optional argument which allow for taking a bias and applying it to each row of the `Matrix`

= Layer implementation
== Zero alloc implementation
- Realized preallocating all the Matrix necessary to compute backward and forward and using mutable mat_mul implementation.
- Every Layer owns its necessary Matrix and share its state comprehensive of the gradients to next or previous Layer.

== Propagation
=== Forward
- The layer will hold the reference to the previous layer output as input, and mutate its internal output state

= Sequential
The class which instances a neural net, it lets you define the layers with variadic arguments.

  == Dimensionality check
  Instead of adding checks on every forward and backard call, one full check in the constructor is used. Exceptions are generated from the `mat_mul` and propagated to the main and enriched with information about the context in which they are raised to provide useful and clear error messages.


= Deserialization of csv file
== Parsing a csv
== Deserialize to Matrix

= Dataset method implementations

= Network instanciation

= Testing
