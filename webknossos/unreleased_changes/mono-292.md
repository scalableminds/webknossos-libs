### Fixed
- `RemoteDataset.open(annotation_id_or_url=...)` now opens the dataset on the server of the annotation URL instead of the current context's server. If the URL contains a sharing token, it is used to access the dataset, so links to public annotations of private datasets work.
