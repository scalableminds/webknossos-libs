# Change Log

All notable changes to the cluster_tools library are documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project uses `MAJOR.MINOR.PATCH` version numbers as described in the [Stability Policy](https://docs.webknossos.org/webknossos-py/stability_policy.html).
For upgrade instructions, please check the respective _Breaking Changes_ sections and the entries starting with **Breaking:**
in the _Changed_ sections.

Changes that are not released yet are in the `unreleased_changes` folder next to this file, one file per pull request.

## [5.4.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.4.0) - 2026-12-22
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.3.2...v5.4.0)

### Added
- The interval in which cluster executors poll for job results and logs can be set with the `CFUT_POLLING_INTERVAL` environment variable (seconds, default 2). [f18bc78](https://github.com/scalableminds/webknossos-libs/commit/f18bc78682884e07dc2a98bea0148b48fe613719) ([mono#223](https://github.com/scalableminds/mono/pull/223))

### Changed
- Shutting down a cluster executor (e.g. Slurm) no longer waits up to 2 s for the thread that polls for job results. [f18bc78](https://github.com/scalableminds/webknossos-libs/commit/f18bc78682884e07dc2a98bea0148b48fe613719) ([mono#223](https://github.com/scalableminds/mono/pull/223))


## [5.3.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.3.2) - 2026-12-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.3.1...v5.3.2)


## [5.3.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.3.1) - 2026-12-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.3.0...v5.3.1)


## [5.3.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.3.0) - 2026-12-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.2.0...v5.3.0)


## [5.2.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.2.0) - 2026-12-01
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.1.0...v5.2.0)


## [5.1.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.1.0) - 2026-11-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.0.0...v5.1.0)

### Changed
- Allow newer versions of `typing-extensions` (4.16+). [#112](https://github.com/scalableminds/mono/pull/112)
- Type checking (`./typecheck.sh`) uses pyrefly instead of mypy. Non-overlapping container checks (`x in [y]`), which mypy reported with `strict_equality`, are no longer checked. In the `Executor` protocol, the `futures` parameter of `as_completed` and the `fn` and `iterables` parameters of `map` are positional-only, because the executors name them differently. [#116](https://github.com/scalableminds/mono/pull/116)
- Dropped support for Python 3.10, which has reached its end of life. Python 3.11 or newer is now required. [#113](https://github.com/scalableminds/mono/pull/113)


## [5.0.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.0.0) - 2026-11-23
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.4.0...v5.0.0)


## [4.4.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.4.0) - 2026-11-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.3.3...v4.4.0)


## [4.3.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.3.3) - 2026-10-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.3.2...v4.3.3)


## [4.3.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.3.2) - 2026-10-21
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.3.1...v4.3.2)


## [4.3.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.3.1) - 2026-10-19
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.3.0...v4.3.1)


## [4.3.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.3.0) - 2026-10-19
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.5...v4.3.0)

### Added
- Added the `OutputStore` interface (with `FileOutputStore` as the default) that executors use to persist job outputs and, for cluster executors, to poll for job completion and read results back. Passing a custom store via `get_executor(..., output_store=...)` allows storing results in non-filesystem storage (e.g. a database), in which case no output pickle files are written at all. Output locations are selected with `map_to_futures(..., output_key_getter=...)` and `submit(..., __cfut_options={"output_key": ...})`; `output_pickle_path_getter`/`output_pickle_path` are kept as deprecated aliases for the file store. [#1547](https://github.com/scalableminds/webknossos-libs/pull/1547)

### Changed
- Cluster executors delete transient outputs (jobs without a custom output key) right after reading the result or the error, instead of keeping them until executor shutdown. Failed ones were not deleted at all before. [#1547](https://github.com/scalableminds/webknossos-libs/pull/1547)

### Deprecated
- Deprecated `map_to_futures(..., output_pickle_path_getter=...)` and `__cfut_options={"output_pickle_path": ...}` in favor of `output_key_getter` and `output_key`. [#1547](https://github.com/scalableminds/webknossos-libs/pull/1547)


## [4.2.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.5) - 2026-10-14
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.4...v4.2.5)


## [4.2.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.4) - 2026-10-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.3...v4.2.4)


## [4.2.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.3) - 2026-10-12
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.2...v4.2.3)

### Deprecated
- The `dask`, `kubernetes` and `pbs` executors are deprecated. They will be removed in the next major release. [#1565](https://github.com/scalableminds/webknossos-libs/pull/1565)


## [4.2.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.2) - 2026-10-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.1...v4.2.2)


## [4.2.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.1) - 2026-10-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.0...v4.2.1)


## [4.2.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.0) - 2026-10-05
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.1.1...v4.2.0)


## [4.1.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.1.1) - 2026-09-22
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.1.0...v4.1.1)


## [4.1.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.1.0) - 2026-09-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.7.0...v4.1.0)


## [3.7.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.7.0) - 2026-08-12
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.6.0...v3.7.0)


## [3.6.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.6.0) - 2026-08-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.6...v3.6.0)


## [3.5.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.6) - 2026-07-20
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.5...v3.5.6)


## [3.5.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.5) - 2026-07-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.4...v3.5.5)


## [3.5.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.4) - 2026-07-08
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.3...v3.5.4)

### Fixed
- Pass the configured `job_resources` that Slurm's `srun` does not automatically inherit from the enclosing `sbatch` job (e.g. `cpus-per-task`, `gpus`) also to the `srun` call within the generated `sbatch` script, since Slurm versions >=22.05 no longer inherit these settings automatically, leading to `SlurmExecutor` jobs failing with errors such as `srun: fatal: cpus-per-task set by two different environment variables...` on some clusters. [#1483](https://github.com/scalableminds/webknossos-libs/pull/1483)



## [3.5.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.3) - 2026-06-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.2...v3.5.3)

### Changed
- Upgraded `mypy` to `2.1.0`. [#1482](https://github.com/scalableminds/webknossos-libs/pull/1482)

### Fixed
- Longer polling for log files of finished jobs in `forward_log` to prevent unhandled `TailError`s when a cluster job completes but the log file is not yet visible from the head node e.g. due to a slow NFS. [#1480](https://github.com/scalableminds/webknossos-libs/pull/1480)


## [3.5.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.2) - 2026-06-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.1...v3.5.2)


## [3.5.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.1) - 2026-06-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.0...v3.5.1)


## [3.5.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.0) - 2026-06-02
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.4.3...v3.5.0)


## [3.4.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.4.3) - 2026-05-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.4.2...v3.4.3)


## [3.4.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.4.2) - 2026-04-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.4.1...v3.4.2)


## [3.4.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.4.1) - 2026-04-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.4.0...v3.4.1)

### Fixed
- Fixed a bug where the name of the tasks in the BatchingExecutor was not set correctly.



## [3.4.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.4.0) - 2026-04-23
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.3.0...v3.4.0)

### Added
- Added BatchingExecutor. [#1442](https://github.com/scalableminds/webknossos-libs/pull/1442)


## [3.3.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.3.0) - 2026-03-31
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.2.4...v3.3.0)


## [3.2.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.2.4) - 2026-03-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.2.3...v3.2.4)


## [3.2.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.2.3) - 2026-03-16
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.2.2...v3.2.3)


## [3.2.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.2.2) - 2026-03-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.2.1...v3.2.2)


## [3.2.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.2.1) - 2026-03-02
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.2.0...v3.2.1)


## [3.2.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.2.0) - 2026-02-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.5...v3.2.0)


## [3.1.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.5) - 2026-02-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.4...v3.1.5)


## [3.1.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.4) - 2026-01-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.3...v3.1.4)


## [3.1.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.3) - 2026-01-15
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.2...v3.1.3)


## [3.1.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.2) - 2026-01-14
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.1...v3.1.2)


## [3.1.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.1) - 2026-01-14
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.0...v3.1.1)


## [3.1.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.0) - 2025-12-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.0.4...v3.1.0)


## [3.0.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.0.4) - 2025-11-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.0.3...v3.0.4)


## [3.0.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.0.3) - 2025-11-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.0.2...v3.0.3)


## [3.0.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.0.2) - 2025-11-10
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.0.1...v3.0.2)


## [3.0.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.0.1) - 2025-10-30
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.0.0...v3.0.1)


## [3.0.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.0.0) - 2025-10-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.5.0...v3.0.0)

### Breaking Changes
- Deprecate the `dask` and `kubernetes` executors. They will be removed in a future version. [#1375](https://github.com/scalableminds/webknossos-libs/pull/1375)


## [2.5.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.5.0) - 2025-10-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.12...v2.5.0)


## [2.4.12](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.12) - 2025-09-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.11...v2.4.12)


## [2.4.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.11) - 2025-09-02
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.10...v2.4.11)


## [2.4.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.10) - 2025-08-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.9...v2.4.10)


## [2.4.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.9) - 2025-08-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.8...v2.4.9)


## [2.4.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.8) - 2025-08-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.7...v2.4.8)


## [2.4.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.7) - 2025-07-30
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.6...v2.4.7)


## [2.4.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.6) - 2025-07-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.5...v2.4.6)


## [2.4.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.5) - 2025-07-16
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.4...v2.4.5)

### Fixed
- Fixed that sometimes not all slurm jobs were canceled when an executor was killed. [#1317](https://github.com/scalableminds/webknossos-libs/pull/1317)
- Fixed that when multiple cluster executors were instantiated in the same process, the original SIGINT handler sometimes was no longer called, leading to the main application not shutting down correctly after a SIGINT signal. [#1317](https://github.com/scalableminds/webknossos-libs/pull/1317)



## [2.4.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.4) - 2025-07-14
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.3...v2.4.4)


## [2.4.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.3) - 2025-07-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.2...v2.4.3)


## [2.4.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.2) - 2025-07-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.1...v2.4.2)


## [2.4.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.1) - 2025-07-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.0...v2.4.1)


## [2.4.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.0) - 2025-06-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.11...v2.4.0)


## [2.3.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.11) - 2025-06-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.10...v2.3.11)


## [2.3.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.10) - 2025-06-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.9...v2.3.10)


## [2.3.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.9) - 2025-06-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.8...v2.3.9)

### Changed
- Use `sacct` to detect out of memory errors instead of `seff` for Slurm executor. [#1297](https://github.com/scalableminds/webknossos-libs/pull/1297)


## [2.3.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.8) - 2025-05-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.7...v2.3.8)


## [2.3.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.7) - 2025-05-27
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.6...v2.3.7)


## [2.3.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.6) - 2025-05-20
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.5...v2.3.6)


## [2.3.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.5) - 2025-05-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.4...v2.3.5)


## [2.3.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.4) - 2025-05-12
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.3...v2.3.4)


## [2.3.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.3) - 2025-05-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.2...v2.3.3)


## [2.3.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.2) - 2025-04-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.1...v2.3.2)


## [2.3.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.1) - 2025-04-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.0...v2.3.1)


## [2.3.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.0) - 2025-04-22
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.2.0...v2.3.0)


## [2.2.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.2.0) - 2025-04-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.1.0...v2.2.0)


## [2.1.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.1.0) - 2025-04-01
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.7...v2.1.0)


## [2.0.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.7) - 2025-03-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.6...v2.0.7)


## [2.0.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.6) - 2025-03-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.5...v2.0.6)


## [2.0.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.5) - 2025-03-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.4...v2.0.5)


## [2.0.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.4) - 2025-03-19
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.3...v2.0.4)


## [2.0.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.3) - 2025-03-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.2...v2.0.3)


## [2.0.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.2) - 2025-03-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.1...v2.0.2)


## [2.0.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.1) - 2025-03-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.0...v2.0.1)


## [2.0.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.0) - 2025-03-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.10...v2.0.0)

### Breaking Changes
- The deprecated executor `WrappedProcessPoolExecutor` was removed. Use `MultiprocessingExecutor` instead. [#1244](https://github.com/scalableminds/webknossos-libs/pull/1244)
- The deprecated execution strategy `test_pickling` was removed. Use `multiprocessing_with_pickling` instead. [#1244](https://github.com/scalableminds/webknossos-libs/pull/1244)
- The deprecated execution strategy `debug_sequential` was removed. Use `sequential` instead. [#1244](https://github.com/scalableminds/webknossos-libs/pull/1244)


## [0.16.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.10) - 2025-02-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.9...v0.16.10)


## [0.16.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.9) - 2025-02-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.8...v0.16.9)


## [0.16.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.8) - 2025-02-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.7...v0.16.8)


## [0.16.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.7) - 2025-02-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.6...v0.16.7)


## [0.16.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.6) - 2025-02-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.5...v0.16.6)


## [0.16.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.5) - 2025-01-30
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.4...v0.16.5)


## [0.16.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.4) - 2025-01-23
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.3...v0.16.4)


## [0.16.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.3) - 2025-01-21
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.2...v0.16.3)


## [0.16.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.2) - 2024-12-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.1...v0.16.2)


## [0.16.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.1) - 2024-12-05
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.0...v0.16.1)


## [0.16.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.0) - 2024-11-27
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.11...v0.16.0)

### Breaking Changes
- Removed the `map_unordered` function of executors. [#1193](https://github.com/scalableminds/webknossos-libs/pull/1193)

### Changed
- Deprecated the test_pickling and debug_sequential executor strategies. The strategies multiprocessing_with_pickling and sequential should be used instead. [#1193](https://github.com/scalableminds/webknossos-libs/pull/1193)
- The sequential executor strategy no longer uses multiprocessing functionality internally and instead executes functions sequentially and synchronously in the same process. [#1193](https://github.com/scalableminds/webknossos-libs/pull/1193)


## [0.15.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.11) - 2024-11-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.10...v0.15.11)


## [0.15.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.10) - 2024-11-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.9...v0.15.10)


## [0.15.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.9) - 2024-11-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.8...v0.15.9)


## [0.15.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.8) - 2024-11-15
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.7...v0.15.8)


## [0.15.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.7) - 2024-10-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.6...v0.15.7)


## [0.15.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.6) - 2024-10-16
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.5...v0.15.6)

### Changed
- Replaced the Python package manager `poetry` with `uv`. [#1199](https://github.com/scalableminds/webknossos-libs/pull/1199)


## [0.15.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.5) - 2024-09-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.4...v0.15.5)


## [0.15.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.4) - 2024-09-23
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.3...v0.15.4)


## [0.15.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.3) - 2024-09-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.2...v0.15.3)


## [0.15.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.2) - 2024-09-05
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.1...v0.15.2)


## [0.15.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.1) - 2024-08-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.0...v0.15.1)


## [0.15.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.0) - 2024-08-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.26...v0.15.0)


## [0.14.26](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.26) - 2024-07-22
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.25...v0.14.26)


## [0.14.25](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.25) - 2024-07-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.24...v0.14.25)


## [0.14.24](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.24) - 2024-07-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.23...v0.14.24)


## [0.14.23](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.23) - 2024-06-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.22...v0.14.23)


## [0.14.22](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.22) - 2024-05-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.21...v0.14.22)


## [0.14.21](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.21) - 2024-05-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.20...v0.14.21)


## [0.14.20](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.20) - 2024-04-23
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.19...v0.14.20)

### Changed
- Array jobs are spawned faster now, because common meta data is not serialized for each subjob. The performance improvement is especially big, when custom logging code is configured for array jobs. [#1042](https://github.com/scalableminds/webknossos-libs/pull/1042)
- Updated ruff to v0.4.0 [1047](https://github.com/scalableminds/webknossos-libs/pull/1047)


## [0.14.19](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.19) - 2024-04-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.18...v0.14.19)

### Changed
- Moved the dependencies for Kubernetes and Dask support into optional extras that need to be installed separately. Either with `poetry install --all-extras or pip install -e "all"`. [#1024](https://github.com/scalableminds/webknossos-libs/pull/1024)


## [0.14.18](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.18) - 2024-04-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.17...v0.14.18)


## [0.14.17](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.17) - 2024-04-10
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.16...v0.14.17)


## [0.14.16](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.16) - 2024-04-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.15...v0.14.16)

### Changed
- Replaced black+isort formatters and pylint linter with ruff. [#1023](https://github.com/scalableminds/webknossos-libs/pull/1023)


## [0.14.15](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.15) - 2024-02-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.14...v0.14.15)

### Fixed
- Fixed working directory propagation in DaskExecutor. [#994](https://github.com/scalableminds/webknossos-libs/pull/994)



## [0.14.14](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.14) - 2024-01-12
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.13...v0.14.14)


## [0.14.13](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.13) - 2024-01-02
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.12...v0.14.13)


## [0.14.12](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.12) - 2023-12-19
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.11...v0.14.12)


## [0.14.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.11) - 2023-12-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.10...v0.14.11)


## [0.14.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.10) - 2023-12-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.9...v0.14.10)


## [0.14.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.9) - 2023-11-29
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.8...v0.14.9)

### Changed
- Added check whether any dask worker has enough resources for the submitted job in the `DaskExecutor`. [#967](https://github.com/scalableminds/webknossos-libs/pull/967)


## [0.14.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.8) - 2023-11-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.7...v0.14.8)

### Breaking Changes
- Manually setting the `SLURM_CPU_BIND` environment variable before job submission is no longer supported. [#969](https://github.com/scalableminds/webknossos-libs/pull/969)

### Fixed
- Fixed the nested scheduling of Slurm jobs for Slurm versions >= 22.05. [#969](https://github.com/scalableminds/webknossos-libs/pull/969)



## [0.14.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.7) - 2023-11-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.6...v0.14.7)


## [0.14.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.6) - 2023-11-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.5...v0.14.6)

### Added
- Added SIGINT handling to `DaskExecutor`. [#959](https://github.com/scalableminds/webknossos-libs/pull/959)
- Added support for resources (e.g. mem, cpus) to `DaskExecutor`. [#959](https://github.com/scalableminds/webknossos-libs/pull/959)
- The cluster address for the `DaskExecutor` can be configured via the `DASK_ADDRESS` env var. [#959](https://github.com/scalableminds/webknossos-libs/pull/959)

### Changed
- Tasks using the `DaskExecutor` are run in their own process. This is required to not block the GIL for the dask worker to communicate with the scheduler. Env variables are propagated to the task processes. [#959](https://github.com/scalableminds/webknossos-libs/pull/959)


## [0.14.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.5) - 2023-11-08
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.4...v0.14.5)


## [0.14.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.4) - 2023-11-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.3...v0.14.4)

### Changed
- Upgrades mypy to 1.6. [#956](https://github.com/scalableminds/webknossos-libs/pull/956)



## [0.14.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.3) - 2023-10-19
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.2...v0.14.3)


## [0.14.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.2) - 2023-10-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.1...v0.14.2)


## [0.14.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.1) - 2023-10-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.0...v0.14.1)


## [0.14.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.0) - 2023-10-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.7...v0.14.0)

### Breaking Changes
- Dropped support for Python 3.7. [#943](https://github.com/scalableminds/webknossos-libs/pull/943)
- Please use `Executor.as_completed` instead of `concurrent.futures.as_completed` because the latter will not work for `DaskExecutor` futures. [#943](https://github.com/scalableminds/webknossos-libs/pull/943)

### Added
- Added `DaskScheduler` (only Python >= 3.9). [#943](https://github.com/scalableminds/webknossos-libs/pull/943)

### Changed
- The exported `Executor` type is now implemented as a protocol.  [#943](https://github.com/scalableminds/webknossos-libs/pull/943)


## [0.13.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.7) - 2023-10-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.6...v0.13.7)


## [0.13.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.6) - 2023-08-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.5...v0.13.6)


## [0.13.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.5) - 2023-08-15
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.4...v0.13.5)


## [0.13.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.4) - 2023-08-14
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.3...v0.13.4)


## [0.13.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.3) - 2023-08-08
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.2...v0.13.3)


## [0.13.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.2) - 2023-07-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.1...v0.13.2)

### Added
- From now on the cluster tools will detect if slurm jobs were killed, because they exceeded the configured time limit, and throw a `RemoteTimeLimitException` indicating the issue instead of a generic `RemoteException`. If it is unclear whether a job was killed because of the time or memory limit, a `RemoteResourceLimitException` is thrown. [#929](https://github.com/scalableminds/webknossos-libs/pull/929)


## [0.13.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.1) - 2023-07-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.0...v0.13.1)


## [0.13.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.0) - 2023-06-21
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.6...v0.13.0)


## [0.12.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.6) - 2023-06-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.5...v0.12.6)


## [0.12.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.5) - 2023-06-01
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.4...v0.12.5)


## [0.12.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.4) - 2023-05-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.3...v0.12.4)

### Changed
- Upgrades `black`, `mypy`, `pylint`, `pytest`. [#873](https://github.com/scalableminds/webknossos-libs/pull/873)


## [0.12.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.3) - 2023-02-22
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.2...v0.12.3)


## [0.12.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.2) - 2023-02-20
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.1...v0.12.2)


## [0.12.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.1) - 2023-02-16
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.0...v0.12.1)


## [0.12.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.0) - 2023-02-10
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.11.4...v0.12.0)


## [0.11.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.11.4) - 2023-02-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.11.3...v0.11.4)

### Fixed
- Fixed the execution of non-array jobs using slurm. [#864](https://github.com/scalableminds/webknossos-libs/pull/864)



## [0.11.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.11.3) - 2023-02-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.11.2...v0.11.3)


## [0.11.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.11.2) - 2023-01-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.11.1...v0.11.2)

### Fixed
- Fixed `TypeError` when aborting a run that occurred under certain circumstances. [#851](https://github.com/scalableminds/webknossos-libs/pull/851)



## [0.11.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.11.1) - 2023-01-05
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.11.0...v0.11.1)

### Changed
- When using the slurm or pbs distribution strategy, scheduled jobs are automatically canceled when aborting a run, i.e. if the SIGINT signal is received. [#838](https://github.com/scalableminds/webknossos-libs/pull/838)


## [0.11.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.11.0) - 2022-12-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.27...v0.11.0)


## [0.10.27](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.27) - 2022-12-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.26...v0.10.27)


## [0.10.26](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.26) - 2022-12-05
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.25...v0.10.26)


## [0.10.25](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.25) - 2022-11-29
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.24...v0.10.25)


## [0.10.24](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.24) - 2022-11-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.23...v0.10.24)


## [0.10.23](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.23) - 2022-11-01
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.22...v0.10.23)


## [0.10.22](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.22) - 2022-10-27
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.21...v0.10.22)


## [0.10.21](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.21) - 2022-10-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.20...v0.10.21)


## [0.10.20](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.20) - 2022-10-20
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.19...v0.10.20)


## [0.10.19](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.19) - 2022-10-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.18...v0.10.19)


## [0.10.18](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.18) - 2022-09-29
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.17...v0.10.18)


## [0.10.17](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.17) - 2022-09-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.16...v0.10.17)


## [0.10.16](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.16) - 2022-09-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.14...v0.10.16)


## [0.10.14](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.14) - 2022-08-30
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.13...v0.10.14)


## [0.10.13](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.13) - 2022-08-22
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.12...v0.10.13)


## [0.10.12](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.12) - 2022-08-15
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.11...v0.10.12)


## [0.10.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.11) - 2022-08-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.10...v0.10.11)


## [0.10.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.10) - 2022-07-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.9...v0.10.10)


## [0.10.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.9) - 2022-07-22
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.8...v0.10.9)

### Fixed
- Suppress spurious ConnectionResetErrors when using multiprocessing. [#770](https://github.com/scalableminds/webknossos-libs/pull/770)



## [0.10.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.8) - 2022-07-15
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.7...v0.10.8)


## [0.10.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.7) - 2022-07-14
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.6...v0.10.7)


## [0.10.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.6) - 2022-06-27
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.5...v0.10.6)


## [0.10.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.5) - 2022-06-15
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.4...v0.10.5)


## [0.10.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.4) - 2022-06-15
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.3...v0.10.4)


## [0.10.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.3) - 2022-06-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.2...v0.10.3)

### Added
- Detect when slurm jobs crash due to being out-of-memory. [#739](https://github.com/scalableminds/webknossos-libs/pull/739)


## [0.10.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.2) - 2022-05-20
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.1...v0.10.2)

### Fixed
- Fix `_log() got unexpected keyword argument: 'file'` error for newer Python versions. [#735](https://github.com/scalableminds/webknossos-libs/pull/735)


## [0.10.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.1) - 2022-05-10
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.0...v0.10.1)


## [0.10.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.0) - 2022-05-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.24...v0.10.0)


## [0.9.24](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.24) - 2022-05-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.23...v0.9.24)


## [0.9.23](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.23) - 2022-05-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.22...v0.9.23)


## [0.9.22](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.22) - 2022-05-02
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.21...v0.9.22)


## [0.9.21](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.21) - 2022-04-20
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.20...v0.9.21)


## [0.9.20](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.20) - 2022-04-20
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.19...v0.9.20)


## [0.9.19](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.19) - 2022-04-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.18...v0.9.19)

### Fixed
- Fixed that the ProcessPoolExecutor by the cluster tools would also create a checkpoint if the job failed. This was a regression introduced by #686. [#692](https://github.com/scalableminds/webknossos-libs/pull/692)


## [0.9.18](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.18) - 2022-04-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.17...v0.9.18)

### Breaking Changes
- The cluster-tools serialize the output of a job in the format `(wasSuccessful, result_value)` to a pickle file if `output_pickle_path` is provided and multiprocessing is used. This is consistent with how it is already done when using a cluster executor (e.g., slurm). [#686](https://github.com/scalableminds/webknossos-libs/pull/686)


## [0.9.17](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.17) - 2022-04-05
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.16...v0.9.17)


## [0.9.16](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.16) - 2022-03-31
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.15...v0.9.16)


## [0.9.15](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.15) - 2022-03-31
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.14...v0.9.15)

### Breaking Changes
- The `multiprocessing` executor now uses `spawn` as default start method. `fork` and `forkserver` can be used by supplying a `start_method` argument (e.g. `cluster_tools.get_executor("multiprocessing", start_method="forkserver")`) or by setting the `MULTIPROCESSING_DEFAULT_START_METHOD` environment variable. [#662](https://github.com/scalableminds/webknossos-libs/pull/662)


## [0.9.14](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.14) - 2022-03-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.13...v0.9.14)


## [0.9.13](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.13) - 2022-03-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.12...v0.9.13)


## [0.9.12](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.12) - 2022-03-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.11...v0.9.12)


## [0.9.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.11) - 2022-03-16
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.10...v0.9.11)


## [0.9.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.10) - 2022-03-15
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.9...v0.9.10)


## [0.9.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.9) - 2022-03-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.8...v0.9.9)


## [0.9.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.8) - 2022-02-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.7...v0.9.8)


## [0.9.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.7) - 2022-02-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.6...v0.9.7)

### Added
* Added `KubernetesExecutor` for parallelizing Python scripts on a Kubernetes cluster. [#600](https://github.com/scalableminds/webknossos-libs/pull/600)


## [0.9.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.6) - 2022-02-15
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.5...v0.9.6)

### Added
- Automatically detect when a multiprocessing context is set up without using an `if __name__ == "__main__"` guard in the main module. [#598](https://github.com/scalableminds/webknossos-libs/pull/598)


## [0.9.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.5) - 2022-02-10
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.4...v0.9.5)


## [0.9.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.4) - 2022-02-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.3...v0.9.4)


## [0.9.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.3) - 2022-02-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.2...v0.9.3)


## [0.9.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.2) - 2022-02-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.1...v0.9.2)


## [0.9.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.1) - 2022-01-31
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.0...v0.9.1)


## [0.9.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.0) - 2022-01-19
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.31...v0.9.0)

### Added
- Allow to configure the MaxArraySize and MaxSubmitJobs slurm limits via the `SLURM_MAX_ARRAY_SIZE` and `SLURM_MAX_SUBMIT_JOBS` environment variables. If the environment variables are not specified, the limits are determined automatically. [#554](https://github.com/scalableminds/webknossos-libs/pull/554)


## [0.8.31](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.31) - 2022-01-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.30...v0.8.31)


## [0.8.30](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.30) - 2021-12-27
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.29...v0.8.30)


## [0.8.29](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.29) - 2021-12-14
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.28...v0.8.29)


## [0.8.28](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.28) - 2021-12-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.27...v0.8.28)

This module did not exist in 0.8.28. See the following notes about the mono-repo migration

# Mono Repo Migration

Before 0.8.29, cluster_tools did not exist in this repository. Instead, v1.1 to v1.61 were maintained in [this repository](https://github.com/scalableminds/cluster_tools/releases).
Note that 0.8.29 is newer than 1.61.
The poor naming was a sacrifice during the mono-repo migration which enforced synchronized versioning between all packages (e.g., wkcuber and webknossos).
To avoid version conflicts in the future, the first major release for webknossos-libs will be v2.
