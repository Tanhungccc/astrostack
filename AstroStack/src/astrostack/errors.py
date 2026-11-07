"""Shared application exceptions."""


class StackError(RuntimeError):
    """Raised for invalid FITS processing inputs or output configuration."""


class PCRegistrationError(StackError):
    """Phase-correlation registration failed with a typed reject reason.

    ``reason`` is one of the frozen telemetry keys (card 41 A.6 / card 28 §6):
    ``pc_flat_field``, ``pc_no_peak``, ``pc_ratio_below_gate``,
    ``pc_shift_out_of_bounds``.  Every estimator-internal failure raises —
    the ladder never downgrades a PC failure to a silent ``(0, 0)`` shift.
    """

    def __init__(self, reason: str, detail: str):
        self.reason = reason
        super().__init__(f"phase-correlation registration failed [{reason}]: {detail}")
