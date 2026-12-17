# Cluster Tools

[![Build Status](https://img.shields.io/github/actions/workflow/status/scalableminds/webknossos-libs/.github/workflows/ci.yml?branch=master)](https://github.com/scalableminds/webknossos-libs/actions?query=workflow%3A%22CI%22)
[![Code Style](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://docs.astral.sh/ruff/)


This package provides python `Executor` classes for distributing tasks on a Slurm cluster, Kubernetes, Dask or via multi processing.

## Example

```python
import cluster_tools

def square(n):
  return n * n

if __name__ == '__main__':
  strategy = "slurm"  # other valid values are "multiprocessing" and "sequential"
  with cluster_tools.get_executor(strategy) as executor:
    result = list(executor.map(square, [2, 3, 4]))
    assert result == [4, 9, 16]
```

## Installation
The `cluster_tools` package requires at least Python 3.9.

You can install it from [pypi](https://pypi.org/project/cluster_tools/), e.g. via pip:

```bash
pip install cluster_tools
```

By default only the dependencies for running jobs on Slurm and via multiprocessing are installed. 
For Kubernetes and Dask run:

```bash
pip install cluster_tools[kubernetes]
pip install cluster_tools[dask]
```

> **Deprecation notice:** The Dask, Kubernetes and PBS executors are deprecated and will be removed in the next major release of `cluster_tools`.

## Configuration

### Slurm

The `cluster_tools` automatically determine the slurm limit for maximum array job size and split up larger job batches into multiple smaller batches.
Also, the slurm limit for the maximum number of jobs which are allowed to be submitted by a user at the same time is honored by looking up the number of currently submitted jobs and only submitting new batches if they fit within the limit.

If you would like to configure these limits independently, you can do so by setting the `SLURM_MAX_ARRAY_SIZE` and `SLURM_MAX_SUBMIT_JOBS` environment variables. You can also limit the maximum number of simultaneously running tasks within the slurm array job(s) by using the `SLURM_MAX_RUNNING_SIZE` environment variable.

#### Sharding the `.cfut` directory

For large array jobs, every task creates its input pickle, output pickle and log file in the single `.cfut` directory.
On shared file systems such as GPFS, many nodes creating files in the same directory can cause lock contention.
To spread these files over sub directories, set the environment variable `CFUT_SHARD_SIZE` (Slurm executor only):

- unset, empty or `0`: no sharding (default), all files are stored directly in the `.cfut` directory.
- a positive integer N: the files of the array job tasks are stored in the sub directories `shard00000`, `shard00001`, … of the `.cfut` directory, with N tasks per sub directory.
- other values (negative or non-integer) raise a `ValueError`.

Each executor numbers the tasks of all its `map_to_futures` calls consecutively, and task number `n` is stored in `shard<n // N>`.
This includes its input pickle, output pickle and log file, and, for the first task of a call, the call's shared files (e.g. the pickled function).
Since many small calls continue the numbering, this also shards the batching executor (e.g. `slurm+batching`), which submits every batch as its own job.
Jobs submitted with `submit` are not sharded.
Empty shard directories are removed when the executor shuts down.
The generated job script always exports `CFUT_SHARD_SIZE` (`0` if unset), and with sharding also `CFUT_SHARD_OFFSET` (the task number of the call's first task), so that the workers use the same layout as the submitting process.
The Kubernetes and PBS executors raise a `ValueError` if `CFUT_SHARD_SIZE` is set to a positive value.

Slurm starts the tasks of an array job roughly in order, so the running tasks have consecutive task numbers.
To spread them over several directories, choose N well below the number of tasks that run at the same time.

Known limitations:

- If sharding is enabled, Slurm's `--output` points to `/dev/null` and the job script redirects the output of each array task into its shard itself.
  Therefore, messages that Slurm writes itself (e.g. a time limit notice or an out-of-memory kill by `slurmstepd`) are not part of the log files.
  The job state (e.g. `TIMEOUT` or `OUT_OF_MEMORY`) can still be queried with `sacct`.

### Kubernetes

#### Resource configuration

| Key                 | Description                                                                                                                                                                                                                                                              | Example                                 |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------- |
| `namespace`         | Kubernetes namespace for the resources to be created. Will be created if not existent.                                                                                                                                                                                   | `cluster-tools`                         |
| `node_selector`     | Which nodes to utilize for the processing. Needs to be a [Kubernetes `nodeSelector` object](https://kubernetes.io/docs/concepts/scheduling-eviction/assign-pod-node/).                                                                                                   | `{"kubernetes.io/hostname": "node001"}` |
| `image`             | The docker image for the containerized jobs to run in. The image needs to have the same version of `cluster_tools` and the code to run installed and in the `PYTHONPATH`.                                                                                                | `scalableminds/voxelytics:latest`       |
| `mounts`            | Additional mounts for the containerized jobs. The current working directory and the `.cfut` directory are automatically mounted.                                                                                                                                         | `["/srv", "/data"]`                     |
| `cpu`               | [CPU requirements](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/) for this job.                                                                                                                                                         | `4`                                     |
| `memory`            | [Memory requirements](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/) for this job. Not required, but highly recommended to avoid congestion. Without resource requirements, all jobs will be run in parallel and RAM will run out soon. | `16G`                                   |
| `python_executable` | The python executable may differ in the docker image from the one in the current environment. For images based of `FROM python`, it should be `python`. Defaults to `python`.                                                                                            | `python3.8`                             |
| `umask`             | `umask` for the jobs.                                                                                                                                                                                                                                                    | `0002`                                  |

#### Notes

- The jobs are run with the current `uid:gid`.
- The jobs are removed 7 days after completion (successful or not).
- The logs are stored in the `.cfut` directory. This is actually redundant, because Kubernetes also stores them.
- Pods are not restarted upon error.
- Requires Kubernetes ≥ 1.23.
- [Kubernetes cluster configuration](https://kubernetes.io/docs/concepts/configuration/organize-cluster-access-kubeconfig/) is expected to be the same as for `kubectl`, i.e. in `~/.kube/config` or similar.

## Dev Setup

```
# See ./dockered-slurm/README.md for troubleshooting
cd dockered-slurm
docker compose up -d
docker exec -it slurmctld bash
docker exec -it c1 bash
```

Make sure to install all extra dependencies, such as Kubernetes, with `uv sync --all-extras`.

Tests can be executed with `cd tests && uv run pytest -s tests.py` after entering the container.
Linting can be run with `./lint.sh`.
Code formatting (black) can be run with `./format.sh`.

## Credits

Thanks to [sampsyo/clusterfutures](https://github.com/sampsyo/clusterfutures) for providing the slurm core abstraction and [giovtorres/slurm-docker-cluster](https://github.com/giovtorres/slurm-docker-cluster) for providing the slurm docker environment which we use for CI based testing.
