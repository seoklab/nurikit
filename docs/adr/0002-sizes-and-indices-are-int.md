# Sizes and indices are `int`

Counts and indices in the library are `int`, not `size_t`. Chemistry needs
far fewer than two billion objects of one kind, and a 32-bit index takes half
the storage of a 64-bit one. The size of a standard container is narrowed
with `static_cast<int>`.
