# Contributing

Bug reports and pull requests are welcome. For a bug, include the compiler, the
platform and the smallest program that shows it.

A change should meet these conditions:

1. **No dependencies.** The headers use the C standard library and nothing else.
   Compiler-specific code needs a portable fallback that gives the same result.
2. **Tests.** `make test` passes, and new behaviour has a test. `nerve.h` stays
   strict C89: `make check-c89`.
3. **Measured claims.** A number in the documentation comes from a program in the
   repository, with its command, machine and limits written down. Report results
   that did not work, too.
4. **Citations.** An algorithm from the literature is added to
   `docs/REFERENCES.md`.

Products built on Nerve belong in their own repositories.
