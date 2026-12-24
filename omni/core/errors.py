"""Error types and the exit codes they map to (contracts/cli.md).

| Code | Meaning |
|---|---|
| 0 | ok |
| 1 | runtime failure (including a failed download) |
| 2 | usage or config error |
| 3 | failed check (tests, anatomy, drift, report validation) |
| 4 | resource error (for example, out of memory) |
"""

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_USAGE = 2
EXIT_CHECK = 3
EXIT_RESOURCE = 4


class OmniError(Exception):
    """Base class for errors with a well-defined exit code."""

    exit_code = EXIT_RUNTIME


class ConfigError(OmniError):
    """A config file or command-line override is invalid."""

    exit_code = EXIT_USAGE


class CheckError(OmniError):
    """A check failed: anatomy, drift, or report validation."""

    exit_code = EXIT_CHECK


class ResourceError(OmniError):
    """Not enough memory or another hardware resource."""

    exit_code = EXIT_RESOURCE


class ArtifactError(OmniError):
    """A download or checksum verification failed."""

    exit_code = EXIT_RUNTIME
