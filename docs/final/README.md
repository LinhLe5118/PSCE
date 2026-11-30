# Final documentation

These pages describe the final state of the project. Everything else under `docs/` is the record of how it got there,
kept unchanged under the evidence rules.

Read in this order:

1. [METHOD.md](METHOD.md): the problem, the label, the Baseline and the six blocks of PSCE (called OEH in the code) with their frozen settings.
2. [DATA.md](DATA.md): the sources, behavior policies and collection steps, and how the data are split between
   meta-training, development and the final tests.
3. [FINAL_TESTS.md](FINAL_TESTS.md): protocols, seals, amendments and registered results of the three final tests, and
   what the evidence supports. Generated from the artifacts by `python -m scripts.reproduce.final_tests_doc`; the
   generator writes "OEH" for the method that the article calls PSCE, and the page is not edited by hand.
4. [HISTORY.md](HISTORY.md): how the final method was reached, with every earlier sealed test and where it is recorded.

Related:

- [Root README](../../README.md): how to reproduce the results on a new machine, the repository map, and the names used
  in the code. [GUIDE.md](../../GUIDE.md): every step of the pipeline with its inputs, outputs and commands.
- [artifacts/README.md](../../artifacts/README.md): which artifact folders the final pipeline reads.
- The article of record is the manuscript of 25 November 2026 (see the [root README](../../README.md#manuscripts));
  it is not stored in this repository. [`paper/`](../../paper/) holds an earlier draft of 17 November 2026 with a
  different title, kept unchanged as a record.
