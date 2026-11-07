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


class WCSBootstrapError(StackError):
    """WCS bootstrap (restricted quad-hash plate solve) failed with a typed reason.

    ``reason`` is one of the frozen telemetry keys (card 34 §11): ``wcs_seed_missing``,
    ``wcs_no_catalog``, ``wcs_few_stars``, ``wcs_few_quads``, ``wcs_no_match``,
    ``wcs_clip_exhausted``, ``wcs_sanity_failed``, ``wcs_scale_out_of_range``,
    ``wcs_no_reference_wcs``.  Every solver-internal failure raises — the
    bootstrap never degrades to a silent "no WCS": the ladder catches the
    error, logs the typed reason and continues the stack WITHOUT WCS
    (loud-but-non-fatal at the ladder rung; fatal at the core solver).
    """

    def __init__(self, reason: str, detail: str):
        self.reason = reason
        super().__init__(f"wcs bootstrap failed [{reason}]: {detail}")
