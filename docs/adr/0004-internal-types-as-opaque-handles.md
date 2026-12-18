# Internal types flow through the public API as opaque handles

Several public `nuri::` functions take or return a type that lives in
`nuri::internal::`: `read_sdf()`, `read_mol2()`, and `read_pdb()` take an
`internal::TextBlock`, `mmcif_load_frame()` and the `write_cif_*()` functions
take `internal::CifFrame`, `CifBlock`, and `CifTable`, and the subgraph
factories take an `internal::IndexSet`. We keep these types in `internal::`
on purpose: a caller receives the object from another library call (a reader,
a parser, a record) and hands it back unchanged, so only the handle is API
and the type's members stay free to change. Moving the types into `nuri::`
would freeze their layout and member functions as public API for the sake of
callers who never look inside them.

## Consequences

- An `internal::` parameter on a public function is not an API smell and is
  not hoisted out of `internal::`.
- Members of such a type are not documented as public API.
- A constructor that exists for convenience, such as the `TextBlock`
  initializer-list constructor, is for tests only.
