### Fixed
- `call_with_retries` now retries S3 `InternalError`s (HTTP 500), which object storages return during outages, whatever their message (e.g. "We encountered an internal error. Please try again."). It also checks the cause of an exception for retryable errors.
