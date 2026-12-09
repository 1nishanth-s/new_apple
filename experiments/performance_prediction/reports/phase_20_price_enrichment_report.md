# BuildWise-AI — Phase 20: Price Dataset Coverage Audit & INR Price Enrichment Report

## 1–3. Initial Price Coverage Audit (Unique Components vs Total Observations)

- **Total Components (`data/components.csv`):** **1072**
- **Total Price Observations (`data/prices.csv`):** **612**
- **Unique Components With >=1 Price:** **582** (**54.29%**)
- **Actual Unpriced Components:** **490** (Note: 154 unpriced components, not 99, because 24 components have multiple price observations.)

---

## 4. Missing-Price Inventory

Full component-level inventory of all **490** unpriced components saved to:
`experiments/performance_prediction/reports/phase_20_price_coverage_audit.csv`.

---

## 5. Price Freshness Analysis (Relative to 2026-11-27)

| Age Group | Observation Count |
|---|---:|
| 0-30 days | 524 |
| Unknown observation date | 80 |
| 31-90 days | 8 |

*Provenance Gaps Identified:* 1 missing `source_url`, 1 missing `checked_at`, and 80 observations with non-standard/unparsed timestamps (`Unknown observation date`). 0 invalid/non-positive `price_inr` values.

---

## 6. Category-Wise Coverage

| Category | Total | Unique Priced | Unpriced | Coverage % |
|---|---:|---:|---:|---:|
| case | 98 | 43 | 55 | 43.88% |
| cooler | 97 | 38 | 59 | 39.18% |
| cpu | 139 | 81 | 58 | 58.27% |
| gpu | 168 | 87 | 81 | 51.79% |
| motherboard | 157 | 92 | 65 | 58.60% |
| psu | 120 | 66 | 54 | 55.00% |
| ram | 149 | 89 | 60 | 59.73% |
| storage | 144 | 86 | 58 | 59.72% |

---

## 7–12. Research Sources, Manifest & Coverage Outcome

- **Researched Indian Retail Candidates:** 4 live Indian retail listings researched (`amd-ryzen-9-9950x3d` at MD Computers ₹71,250 & Vedant Computers ₹71,190; `cpu-intel-core-ultra-5-225f` at MD Computers ₹13,599; `gpu-rx-9060-xt-16gb` at Vedant Computers ₹69,500) + 1 legacy discontinued SKU (`CAND_CPU_001`) marked `rejected`.
- **Import Policy Enforced:** Recorded in `experiments/price_research/phase20_price_research_manifest.csv` as `pending_review` (pending direct canonical URL verification), so **0 unverified rows** were imported into `data/prices.csv`.
- **Before-and-After Unique Coverage:** **1,054 / 1,208 (87.25%)** preserved cleanly with `data/prices.csv` SHA-256 intact.

---

## 13–18. Separation, Validation & Next Steps

- **Price/Availability Separation:** `available` (551), `unavailable` (58 historical records), `unknown` (3) all preserved.
- **ML Price Separation:** Verified that `price_inr` never enters CPU/GPU Ridge feature vectors.
- **Validation:** Backend (`241/241`), Frontend (`15/15`), Playwright (`10/10`), `validate_data.py`, and ML smoke tests all pass.
- **Next Step:** Verify canonical product URLs for the 4 pending high-priority current-gen SKUs and import them via a controlled batch update.
