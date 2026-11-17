"""Card 51 M3b loud-refusal guard, contract flipped by the door move (card 57 §3).

The old F2 guard refused ``--stack-method winsorized|linear_fit`` because the
in-memory GUI pipeline (StreamingStack) supports mean/weighted/sigma_clip only
and accepting them silently degraded to sigma_clip.  `astrostack-adv stack` is
the **pilot** door now (M3b): ``stack_fits`` implements all 9 combines
natively, so those two are ROUNTED, not refused.  What is refused instead is
everything the pilot/services path cannot express yet — requested loudly,
before any input I/O, never silently served by the RAM path:

* ``--lucky`` / ``--lucky-fraction`` — lucky imaging is a RAM StreamingStack
  selection with no file-level form;
* ``--sigma`` / ``--drizzle-scale`` / ``--cfa-pattern`` — the Plan has no
  decision field for them, so the audit could not name what ran.
"""
import pytest

from astrostack.cli_advanced import main


@pytest.mark.parametrize("method", ["winsorized", "linear_fit"])
def test_adv_stack_method_now_routes_through_the_pilot(method):
    """The two formerly refused combines pass the guard (card 57 §5.6).

    They proceed past the guard and fail later on the missing input path —
    the same observable contract the supported methods always had.  A full
    master-producing run lives in tests/test_pilot_services.py.
    """
    rc = main(
        [
            "stack",
            "nonexistent_in",
            "-o",
            "unused_out.fits",
            "--stack-method",
            method,
        ]
    )
    assert rc != 0  # fails on missing input, not on the combine method


@pytest.mark.parametrize(
    ("flag", "pointer"),
    [
        (["--lucky"], "--lucky"),
        (["--lucky", "--lucky-fraction", "0.5"], "--lucky"),
        (["--sigma", "3.0"], "--sigma"),
        (["--drizzle-scale", "3.0"], "--drizzle-scale"),
        (["--cfa-pattern", "RGGB"], "--cfa-pattern"),
    ],
)
def test_unmoved_flags_are_refused_loudly_before_any_io(flag, pointer):
    """Card 51's rule made concrete: unmoved features are refused, not
    silently served by the old path — and the refusal fires before the
    missing input would.  ``--lucky-fraction`` alone is NOT refused: it
    never engaged the feature (historical parse semantics), and with
    ``--lucky`` a fraction >= 1 keeps its documented no-op meaning."""
    with pytest.raises(SystemExit) as exc:
        main(["stack", "nonexistent_in", "-o", "unused_out.fits", *flag])
    msg = str(exc.value)
    assert pointer in msg
    assert "pilot door" in msg


def test_adv_stack_method_supported_still_accepted():
    """The supported methods must NOT hit the loud guard (they proceed
    past the guard and fail later on the missing input path instead)."""
    rc = main(
        [
            "stack",
            "nonexistent_in",
            "-o",
            "unused_out.fits",
            "--stack-method",
            "sigma_clip",
        ]
    )
    assert rc != 0  # fails on missing input, as expected
