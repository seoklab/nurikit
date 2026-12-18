# Read leniently, write strictly, and do not validate inside the writer

Readers are lenient: when the library can make a sane guess at malformed
input it guesses, and it gives up only when no sane guess exists, so that
whatever another program wrote is read if it can be read. Writers are strict:
what the library produces conforms to the format's standard, so that any
other reader can read it. The writer itself does not check its input. Strict
validity is the documented precondition of a C++ write function and the
caller's responsibility: we do not want to validate on every write.

## Considered options

- Validate inside every write function. Rejected: the check would run on
  every write.
- Accept on output whatever the reader accepts. Rejected: that the output
  round-trips through our own reader is not an argument for writing it.

## Consequences

- A lenient reader is intended behavior, not a bug.
- A gap in a writer's strictness that predates the change at hand becomes an
  issue of its own, not part of that change.
- A validator shared by the reading and the building direction takes a
  strictness selector: readers pass lenient, builders pass strict.
- A Python binding checks the precondition for its caller and raises, per
  [ADR 0001](0001-cpp-trusts-the-caller-python-binding-validates.md); the C++
  function stays unchecked.
- One deliberate exception, specific to CIF: a bare `data_` heading (an
  empty block name) passes strict validation and is written, although it is
  not conformant. Other programs write it (RELION and buccaneer, as gemmi's
  CIF grammar notes), and gemmi, Biopython's `MMCIF2Dict`, and RCSB's
  `py-mmcif` all read it. An empty save frame name is still rejected.
