### Added
- The interval in which cluster executors poll for job results and logs can be set with the `CFUT_POLLING_INTERVAL` environment variable (seconds, default 2).

### Changed
- Shutting down a cluster executor (e.g. Slurm) no longer waits up to 2 s for the thread that polls for job results.
