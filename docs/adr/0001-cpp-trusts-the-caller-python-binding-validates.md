# C++ trusts its caller; the Python binding validates everything

The C++ library is classic C++: the code does not babysit its caller.
Violating a documented precondition is the caller's fault and is undefined
behavior. A precondition is guarded only in debug builds, and we prefer that
over a runtime check for performance. We compensate with debug-enabled tests
and with fuzzing, which looks for unintended side effects.

This holds for the core data model, which is typically accessed in a tight
loop. A public top-level API, such as an algorithm entry point, does check
its arguments at runtime and reports a failure.

The Python binding is different. Its callers write Python, so undefined
behavior is not allowed in any case: every code path through the binding
passes validation. To keep repeated checks from becoming a performance
problem, prefer encoding an invariant in structure over checking it again.

## Consequences

- A data accessor does not guard against misuse: `ABSL_DCHECK` the
  precondition, then dereference. Calling it in the wrong state is the
  caller's bug, and a release-mode fallback value, a `nullptr` test, or a
  `std::optional` return would hide that bug.
- On a variant, prefer `std::get_if` and a dereference over `std::get`, which
  throws.
