"""Always-enabled checks for experiment inputs and completed scientific coverage."""


def require(condition: object, message: str, *, error: type[Exception] = ValueError) -> None:
    """Reject an invalid binding without disabling checks under optimized Python.

    Parameters
    ----------
    condition : object
        Required invariant, evaluated by the caller.
    message : str
        Reason the invariant is required.
    error : type of Exception
        Exception type used by the original workflow guard.
    """
    if not condition:
        raise error(message)
