# NuriKit Contributing Guidelines

You'd like to contribute to NuriKit? Great! We're happy to have you on board.

## Reporting issues

Please report any issues you find in the
[issue tracker](https://github.com/seoklab/nurikit/issues).

### Bug reports

If you've found a bug, please create an issue including the following
information in your report:

- The version or commit SHA of NuriKit you're using.
- The version of Python you're using (if it's related to the NuriKit python
  package).
- The OS and version you're using.
- A clear and concise description of what the bug is.
- A minimal code snippet that reproduces the bug.

Unfortunately, we can't fix bugs that we can't reproduce. If you're not sure
how to create a minimal code snippet, please check out
[this guide](https://stackoverflow.com/help/minimal-reproducible-example).

### Suggesting enhancements

If you have an idea for a new feature, please create a new issue with the
following information:

- Rationale for the new feature.
- Journal references for the new feature (if it is scientific).
- Tools that already implement the new feature (if any).

## Developer guide

### Setting up the development environment

Basically, you will be OK with the default packages provided by Ubuntu 20.04+.
The specific requirements for building NuriKit are:

- Linux (macOS builds in CI, but is untested as a development platform)
- [Git](https://git-scm.com/)
- [CMake](https://cmake.org/), version 3.16+
- C/C++ Compilers
  - [GCC](https://gcc.gnu.org/), version 9+
  - [Clang](https://clang.llvm.org/), version 10+

Also, you should have
[installed the latest version of pre-commit](https://pre-commit.com/#install)
and run `pre-commit install --install-hooks` in the root of the repository.

clang-format and clang-tidy are used to format and lint the source code. You
should run these tools before submitting the PR. You can run the tools with
the provided script: `./scripts/run_clang_tools.sh`:

```shellscript
# All files
./scripts/run_clang_tools.sh [-j<nproc>]
# Specific files
./scripts/run_clang_tools.sh [-j<nproc>] src/core/element.cpp include/nuri/core/element.h
```

The script assumes version 16+ of both tools. CI pins the version to a specific
major release; we recommend the same version for local development to avoid
unnecessary churn. Refer
[.github/workflows/_run-clang-tools.yaml](.github/workflows/_run-clang-tools.yaml)
for the exact version used in CI.

### Commit messages

We recommend the
[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) style
for commit messages. This will help us to automatically generate
changelogs and release notes. We've setup the pre-commit hook to check the
commit messages, so it will complain if you don't follow the convention. If
you're not sure how to write a commit message, please check out
[this guide](https://www.conventionalcommits.org/en/v1.0.0/#summary).

Three type choices are specific to this repository: a change to the behavior
of a script under `scripts/` is `feat(scripts)`, a CMake change is `build`,
and a lint or analyzer suppression in library code is `chore(<module>)`.

### Code style

#### C++

All code written in C++ should follow our C++ style guide. It is based on the
[Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html).
However, some of the rules are tailored to our needs. These are the rules that
are different from the Google C++ Style Guide:

##### API design

- Function bodies live in the implementation file. A header keeps only
  templates and trivial bodies: a one-expression accessor, a thin forwarder,
  a constructor that only wires members. A relatively complex body that is
  likely to change is an implementation detail and stays in the `.cpp`,
  unless inlining it is proven performance-critical for downstream callers.
- A data accessor does not guard against misuse; see
  [ADR 0001](docs/adr/0001-cpp-trusts-the-caller-python-binding-validates.md).
- A field with no valid default gets no member initializer: a sanitizer build
  surfaces a missed write; a fabricated default masks it.
- Plain data structs stay aggregates and keep their `= 0` member initializers;
  a constructor (plus `NOLINT`) is ceremony that also forfeits aggregate
  initialization.
- The use of the `explicit` keyword for single-argument constructors is optional.
- Library code reports failure through its return value (`bool`,
  `std::optional`, a negative sentinel, or `ParseResult` in the parsers) and
  logs the reason with `ABSL_LOG`. It does not throw and does not write to
  stdout or stderr.
- Exceptions are allowed in *internal functions*[^1] when external APIs throw,
  but they must not escape the public C++ API.
- All functions, including member functions, must follow the naming convention
  of `lower_case`. This is to match the Python naming convention.

[^1]: Internal functions are functions that are not part of the public C++
      API. They are not declared in the header files, or they are declared
      inside the `nuri::internal` namespace.

##### Idioms

- Sizes and indices are `int`; see
  [ADR 0002](docs/adr/0002-sizes-and-indices-are-int.md).
- Point sets are stored as `Matrix3Xd`, one column per point; see
  [ADR 0003](docs/adr/0003-point-sets-are-3-by-n-matrices.md).
- [Static storage duration](http://en.cppreference.com/w/cpp/language/storage_duration#Storage_duration) objects that are not
  [trivially destructible](http://en.cppreference.com/w/cpp/types/is_destructible)
  are allowed, but they should be declared `const` and must not reference other
  global variables that are not in the same translation unit. This includes
  references to other global variables in the constructor of the global
  variable. This is to avoid the
  [static initialization order fiasco](https://isocpp.org/wiki/faq/ctors#static-init-order).
  Prefer `constexpr` variables over `const` variables if possible.
- An error message that quotes parser input echoes it verbatim. A
  `std::string` with non-UTF-8 bytes is not an error in C++, and how a
  binding converts the message is the binding's concern.
  `internal::ascii_safe()` stays where it serves log output and bytes written
  into an output format.
- Unsafe C-style string manipulation functions are forbidden. Use `absl` for
  string formatting and manipulation.
- Use `nuri::min`/`max`/`minmax`/`clamp` (`include/nuri/utils.h`), not the
  `std::` ones. The `nuri::` variants take trivially copyable types by value
  and return by value, sidestepping a possible dangling-reference problem in
  the `std::` implementations; non-trivial types still bind by reference.
- Don't write inline parameter-name comments (e.g. `foo(/*flag=*/true)`).
  Leave argument annotation to tooling (clangd); don't add them by hand.
- Use `absl::c_*` container algorithms (`absl::c_fill(x, 0)`), not
  iterator-pair `std::` calls.
- Use `absl::flat_hash_map` and `absl::flat_hash_set`, the boost `flat_*`
  containers, or `absl::btree_*`, in place of the slower `std::` associative
  containers.
- Declare a non-template namespace-scope function in a header with `extern`.
- Take Eigen arguments as `ConstRef<T>` or `MutRef<T>`
  (`include/nuri/eigen_config.h`), not as a spelled-out `Eigen::Ref`.
- Do not write nested namespace definitions (`namespace a::b {`).
- Library code draws random numbers only through the helpers in
  `include/nuri/random.h`.
- In a public header, wrap the system and third-party includes in
  `//! @cond` and `//! @endcond`.
- Use `ArrayXb` for boolean arrays, never `std::vector<bool>`, which is not a
  real container of `bool`.
- A flag set is an unsigned `enum class` manipulated with `check_flag()`,
  `update_flag()`, and `set_flag_if()` (`include/nuri/utils.h`).
- For source files, `.cpp` extensions must be used.

##### Floating-point tests and strict-math TUs

- No inline `sqrt(W - r * r)` in a test or in a fast-math translation unit:
  under FMA the difference can come out slightly negative. Store the squares,
  or clamp with `nuri::max(..., 0.0)`.
- An expectation against code built with fast-math uses `EXPECT_DOUBLE_EQ` or
  `EXPECT_NEAR`, never bitwise equality. A tolerance literal reused in a test
  file is one named `k*` constant for every literal of that meaning.
- Code under a strict floating-point contract is scalar `double` in
  internal-linkage functions. Eigen instantiations are linkonce, and the
  linker may keep the copy compiled in a fast-math translation unit.

##### Tooling

- Code should be formatted using `clang-format`, with the provided
  `.clang-format` file. If part of the code needs to be formatted manually for
  some reason, `// clang-format off` and `// clang-format on` comments may be
  used.
- To pin a line break against `clang-format`, end the line with an empty `//`
  comment. Keep `// clang-format off` for tables.
- A `NOLINT` comment cannot suppress a clang static analyzer false positive
  that is reported away from the offending line, such as inside a callee's
  header. Use the `NURI_CLANG_ANALYZER_NOLINT*` macros (`include/nuri/meta.h`)
  for those; `NURI_CLANG_ANALYZER_NOLINT_EXPR` hides a whole expression from
  the analyzer.

#### Python

All code written in Python should follow the
[PEP 8](https://www.python.org/dev/peps/pep-0008/) style guide.

In the binding sources (`python/src`), a `try_` or `check_` prefix marks a
function that takes unverified user input and throws the Python exception when
it is invalid; otherwise it returns the verified value, if it has one. Core
C++ code does not throw, so a throwing helper needs a visible marker at its
call site. Library code (`src/`, `include/`) keeps the ordinary C++ meaning,
where `try_` means "may fail" (and does not throw).

Further rules for the binding sources:

- A C++ function whose precondition is the caller's responsibility is checked
  by its binding, which raises; see
  [ADR 0001](docs/adr/0001-cpp-trusts-the-caller-python-binding-validates.md).
- A wrapper models the native type's real constructor: read the native class
  definition before writing or justifying the wrapper's signature.
- A binding that fills an array allocates the numpy result first, as an
  `NpArrayWrapper` from `py_array_cast<...>()` with `force_copy` or from
  `empty_numpy<...>()`, writes through `.eigen()`, and returns
  `std::move(out).numpy()`. An Eigen temporary converted at the end copies
  the data once more.
- A parameter that goes through `py_array_cast()` stays `typing.Any` in the
  stubs: loose input typing is better than incorrect typing. A return type is
  never `Any` without a stated reason; see `masquerade_cast()` in
  `python/include/nuri/python/utils.h` and `As<T>` in
  `python/include/nuri/python/typing.h`.
- Never include `<pybind11/detail/...>`; include the public header. pybind11
  is exempt from the include-cleaner check for this reason.
- Validate arguments with the shared helpers, passing the Python argument
  name: `check_positive()`, `check_nonneg()`, `check_interval()`,
  `check_finite()`, and `py_check_index()` for indices.
- Return a view of a parent with `kReturnsSubobject`. A property cannot be
  marked as returning a subobject (pybind/pybind11#5046: unsupported, and a
  compile error since pybind/pybind11#5533), so use
  `def_property*_subobject()` instead. Release the GIL with `kThreadSafe`.

#### Vendored dependencies

When a third-party library is needed but cannot be used without vendoring for
any reason (a policy mismatch in most cases), it must be vendored under
`src/third-party/`.

Code under `src/third-party/` is a stepping stone, not an accepted dependency.
Snapshot it verbatim, then in fix-up commits delete factories, pluggable
`virtual` dispatch, `initialize()` and singletons, and global mutable state;
replace them with direct construction, `final`, `constexpr`,
`nuri::internal::rng`, and absl logging.

When a branch is rewritten, the verbatim snapshot and its fix-ups are
provenance: they stay first, and the rebuild starts after them.

### Pull requests

Before opening a pull request, run the tests of the clang `sanitizer` variant.

Once you've finished working on an issue, please create a new pull request with
the following required information:

- Code review checklist (will be automatically generated from the
  [PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) file).
- Tracking issue(s).
- A clear and concise description of what the pull request does.
