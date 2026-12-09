### Fixed
- `--job-resources` in `key=value` format no longer turns dashes in keys into underscores. SLURM options with a dash, such as `cpus-per-task=4`, were passed to `sbatch` as `--cpus_per_task=4`, which it rejected. In `slurm+batching`, the batch size can be given as `batch-size` or `batch_size`, in both formats. For `kubernetes`, dashes in keys are still turned into underscores.
