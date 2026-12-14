# Release notes

This release includes the original experiment and plotting source files; the paper manuscript and the scripts that built or packaged it are not part of the repository. The [source inventory](source_inventory.json) lists the included files with their SHA-256 hashes, which can be used to check file contents. The repository also provides commands to run experiments and check saved results.

## Changes for local use

- Data and output paths are relative to the project or supplied as command arguments.
- Training scripts and small test examples accept a device setting, such as `cpu` or `cuda`.
- File synchronization takes source and destination folders as arguments.
- Worker records use a generic label instead of a computer's hostname.
- The script for the historical budget change only shows the proposed changes by default. Applying them requires `--apply` and the expected original state.
- Public records exclude computer names, process IDs and connection details. Metric values and experiment settings are preserved.
- The Git history begins with the reviewed public files; it does not include the private development history.

These changes preserve the optimizer formulas, full training lengths, seed 42 and evaluation rules.

## Figures and paper

The README figures are taken from the paper: the method overview (Figure 1) and the result and mechanism plots. Table and figure numbers in the README follow the paper, and the README tables are printed from the saved records by `scripts/paper_tables.py`. The paper itself is not part of the repository, and `.gitignore` keeps PDFs out of commits.

## How to read the results

The quick-start example checks that the code runs. Full experiments, configurations deferred after the budget change, and earlier exploratory studies are recorded separately. See the [result guide](../results/README.md) for file locations and the [experiment guide](EXPERIMENTS.md) for the evaluation rules.
