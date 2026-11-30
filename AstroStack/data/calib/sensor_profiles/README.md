# User Sensor Profiles (`PROFILES_DIR` / `ASTROSTACK_SENSOR_PROFILES`)

Place user-installed spcc-database JSON profiles here for short-name lookup:

- Sensor profiles: `<name>.json` containing three `OSC_SENSOR` records with canonical channel keys `"RED"`, `"GREEN"`, `"BLUE"` (and optional `OSC_FILTER` / `OSC_LPF` records).
- White-reference SEDs: `sed_<name>.json` for `sed:<name>`.

Environment variable `ASTROSTACK_SENSOR_PROFILES`:
- Unset: uses this directory (`data/calib/sensor_profiles`).
- Non-empty path: overrides this directory.
- Empty string (`""`): disables user directory lookup (bundled profiles only).
