# Card 46 — Overtake-Siril scorecard & roadmap (pointer card)

**Date:** 2026-11-15 · **Status:** research (không code)
**Full doc:** `docs/astrostackflow/60_Research/Chiến lược vượt Siril.md` (vault, tiếng Việt)
**Inputs:** SIRIL_PARITY.md (87 rows), card 43 §12 (head-to-head measured),
cards 44/45 (pending implementation), siril 1.4.5 shallow clone scan.

## Tóm tắt một trang

**Đo được hôm nay:** PCC physics parity ≤2% (M45) / ≤8% (M33) / 0.6% relative (NGC 7023)
vs Siril PCC — trên pack offline của ta. Siril SPCC CLI crash headless (5 lần bracket).
NGC 7293 ta thua (nền lấn aperture photometry; Siril PSF-fit) — fix = card 44.

**4 trục cấu trúc để vượt (Siril khó vá):** offline-first catalogs · headless-robust +
telemetry · calibration có uncertainty/provenance · solve không cần seed (blind).

**5 lối đi:** blind solve (card 45) · reliability có số · PCC v2 + Teff + σ (card 44) ·
catalog-driven star mask · GPU + zero-config. KHÔNG đuổi: ecosystem breadth, planetary,
livestacking, photometry suite.

**Thứ tự:** P0 card 44 (gate: NGC 7293 scatter < 0.3 dex, giữ parity ≤1%) → P0.5 gain-gate
→ P1 blind solve PoC (gate: 2 master không seed < 90s) → P1.5 mosaic-ghost → P2 GUI
installer + star mask.

## Chứng cứ đo được (bảng rút gọn — full: card 43 §12)

| Field | Ours SPCC-reimpl | Siril PCC | Δ |
|---|---|---|---|
| M45 | (0.729, 1.000, 0.926) | (0.745, 1.000, 0.922) | −2.2% |
| NGC 7293 | scatter 46 dex (thua) | (0.750, 1.000, 0.558) | — |
| NGC 7023 | (0.841, 0.699, 1.000) | (0.669, 0.554, 1.000) | rel-WB +0.6% |
| M33 | (0.727, 1.000, 0.851) | (0.786, 1.000, 0.842) | −7.5% |
