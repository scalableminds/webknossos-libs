### Fixed
- After `webknossos.cli` was imported, S3 requests that failed with a client error, such as a missing bucket or key (HTTP 4xx), were retried 10 times, which took about 29 s. Now only throttling (429), request timeouts (408), server errors and connection errors are retried.
