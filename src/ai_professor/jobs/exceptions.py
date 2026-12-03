"""Job execution exceptions."""


class RunCancelledError(Exception):
    """Raised when a run is stopped by the user."""
