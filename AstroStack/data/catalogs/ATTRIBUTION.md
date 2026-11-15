# Catalog data attribution (plan: offline-first Gaia, card 42)

Data products read or derived for the offline catalog ladder. Per-user
local copies are not redistribution (Gaia DR3 licence, see
`reports/research_20261106/20_licensing_matrix.md`); **bundling any of
these into a distributed artifact requires** the credits below plus a
share-alike note for the Gaia-derived data.

| Pack / data | Source | Licence / credit obligation |
|---|---|---|
| Gaia DR3 (any extract) | ESA Gaia mission, DPAC | CC BY-SA 4.0 (catalogue I/355); credit: "This work has made use of data from the European Space Agency mission Gaia, processed by the Gaia Data Processing and Analysis Consortium (DPAC)" |
| Siril Gaia DR3 astrometric extract | Zenodo DOI 10.5281/zenodo.14692304 (Ian Cass, Adrian Knagg-Baugh, Cécile Melis, Cyril Richard, 2025) | Format spec: arXiv:2501.12466 (CC BY 4.0, DOI 10.5281/zenodo.14697486). Cite the Zenodo record when the pack is used |
| Siril Spectrophotometric Extract (xp_sampled) | Zenodo DOI 10.5281/zenodo.14697693 (restricted) / open mirror **10.5281/zenodo.14738271** — 48 chunk files `siril_cat1_healpix8_xpsamp_<N>.dat` | Same format spec; cite the record |
| ASTAP D05/D20/D50/D80 star databases | Han Kleijn (SourceForge `astap-program/star_databases`) | "Free if credit is given" — credit ESA/Gaia and Han Kleijn as compiler; tile code GPL-3+ (we only read the data files) |
| ASTAP V50/V05 photometry databases | Han Kleijn | Same credit; Johnson-V + Gaia BP-RP contents |
