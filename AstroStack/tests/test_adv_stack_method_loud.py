"""F2 loud-reject guard (AUDIT_WIRING §2-F2, doctrine 26 rule 5).

``astrostack-adv stack --stack-method winsorized|linear_fit`` used to
silently degrade to sigma_clip (stack_map had no entries for those
choices).  The GUI streaming pipeline (StreamingStack) supports
mean/weighted/sigma_clip only, so the fix rejects loudly and points to the
out-of-core CLI, which implements both natively
(``astrostack stack --combine winsorized-sigma|linear-fit``).
"""
import pytest

from astrostack.cli_advanced import main


@pytest.mark.parametrize(
    ("method", "pointer"),
    [
        ("winsorized", "--combine winsorized-sigma"),
        ("linear_fit", "--combine linear-fit"),
    ],
)
def test_adv_stack_method_unsupported_rejects_loudly(method, pointer):
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "stack",
                "nonexistent_in",
                "-o",
                "unused_out.fits",
                "--stack-method",
                method,
            ]
        )
    msg = str(exc.value)
    assert "not supported by the in-memory GUI pipeline" in msg
    assert pointer in msg


def test_adv_stack_method_supported_still_accepted():
    """The four supported methods must NOT hit the loud guard (they proceed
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
