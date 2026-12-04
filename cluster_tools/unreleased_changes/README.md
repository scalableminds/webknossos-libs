# Unreleased changes

Each pull request that changes this package adds one file here, named after the pull request:
`<number>.md` for a pull request of scalableminds/webknossos-libs, `mono-<number>.md` for one of the
monorepo (scalableminds/mono). On release, the files are collected into `../Changelog.md` and
deleted. In the monorepo, `uv run tools/changelog.py new webknossos-libs/cluster_tools` creates the file.

The file uses the sections of the changelog (`Breaking Changes`, `Added`, `Changed`, `Deprecated`, `Fixed`), each with one `- ` entry per change:

```md
### Fixed
- Fixed that ...
```

Leave out the link to the pull request, the release appends it.

Use _Breaking Changes_ only for breaking changes to commonly used API, which make a major release.
Other breaking changes go under _Changed_ and start with **Breaking:**
(see the [stability policy](https://docs.webknossos.org/webknossos-py/stability_policy.html)).
The sections also decide the next version: _Breaking Changes_ → major; _Added_, _Changed_,
_Deprecated_ → minor; _Fixed_ → patch.
