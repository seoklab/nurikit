# `Model.as_dict()` keeps one record per atom

`nuri.fmt.pdb.Model.as_dict()` returns one dictionary per atom, residue, and
chain, with every alternate-location site of an atom included. A columnar
layout (one numpy array per field) was prototyped and was much faster to
build, but we rejected it: consumers turn each record into a typed object,
and a column table gives up the per-field typing of those objects. We also
rejected any export that drops per-site data to become cheaper, because it
is lossy. When this export is slow, the cost to remove is in how the records
are constructed, not in their shape.
