# Point sets are 3-by-N matrices, one column per point

A set of N points is stored as an Eigen `Matrix3Xd`: three rows, one column
per point. Eigen is column-major, so a column-major 3-by-N matrix has the
same memory layout as a row-major N-by-3 array, which is how most Python
numerics encode coordinates. The binding passes such an array between NumPy
and C++ by flipping the axes together with the storage order, and no copy is
needed.

## Consequences

- `py_array_cast<R, C>()` and `empty_numpy<R, C>()` take the Eigen
  dimensions: a NumPy array of shape `(N, 3)` is `<3, Eigen::Dynamic>`.
- An array that is not contiguous in that layout is still copied.
