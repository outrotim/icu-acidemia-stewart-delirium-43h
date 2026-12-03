# Pre-Submission 4-Item Administrative Fill List & GitHub/Zenodo Launch Commands (`v6.0`)

All statistical analyses, figures, checklists, and sanitized code staging are complete. Only **4 personal/institutional fields** (which cannot be auto-filled without risking fabrication) require your direct input before uploading to the journal portal:

| # | Field | Where to Fill | Exact Placeholder to Replace |
|---|---|---|---|
| **1** | **Authors, Affiliations, ORCIDs, CRediT roles, Corresponding Email** | Manuscript `Declarations` + Title Page + `public_release_v60/CITATION.cff` + `docs/COVER_LETTER_TEMPLATES_v58.md` | `[INSERT AUTHOR]`, `[INSERT FROM ADMIN_SUBMISSION_FILL_LIST.md]`, `[CORRESPONDING AUTHOR NAME, DEGREE]` |
| **2** | **PhysioNet CITI Certificate Record ID** | Manuscript `Declarations` + `public_release_v60/README.md` + Cover Letter | `[INSERT CITI ID]` |
| **3** | **Funding & Competing Interests** | Manuscript `Declarations` + Cover Letter | `[INSERT FROM ADMIN_SUBMISSION_FILL_LIST.md]` / `[NO COMPETING INTERESTS / SEE DECLARATIONS]` |
| **4** | **Live Public GitHub URL & Zenodo DOI** | Manuscript `Declarations` + `README.md` + `CHECKLIST_RECORD_TRIPOD_AI_v60.md` + Cover Letter | `https://github.com/outrotim/icu-acidemia-stewart-delirium-43h` (+ Zenodo DOI upon release tag) |

---

## 3-Step Public GitHub + Zenodo DOI Launch (Zero-PII Staged Directory Ready)

The directory `public_release_v60/` has already been audited with `0` local usernames, `0` API keys, `0` `.env` files, and `0` patient-level tables.

```bash
# 1. Push sanitized v6.0 release repo to your GitHub account
cd <PAPER1_ROOT>
git init && git branch -M main
git add . && git commit -m "Release v6.0: reproducible analysis code & canonical aggregate results (43 US hospitals)"
git remote add origin https://github.com/outrotim/icu-acidemia-stewart-delirium-43h.git
git push -u origin main

# 2. Mint permanent Zenodo DOI:
#    - Log in at https://zenodo.org -> Account -> GitHub -> Enable repo toggle
#    - On GitHub -> Releases -> Draft a new release -> Tag: v6.0 -> Publish release
#    - Copy the minted Zenodo DOI (e.g., 10.5281/zenodo.XXXXXXX) into Manuscript Declarations & Cover Letter
```

## Recommended Sequential Submission Order (`v6.0`)
1. **Station 1 (3-day fast trial):** *Journal of Intensive Care* — use `MANUSCRIPT_TRACKA_JIC_ANNMED_v60.md`.
2. **Station 2a (Primary, \$0 Hybrid APC):** *International Journal of Medical Informatics (IJMI)* — use `MANUSCRIPT_TRACKB_IJMI_JMIR_v60.md`.
3. **Station 2b (Primary, 48-h screening, ~\$2,557 OA):** *Annals of Medicine* — use `MANUSCRIPT_TRACKA_JIC_ANNMED_v60.md`.
4. **Station 3 (Floor, \$0 Hybrid APC):** *Journal of Critical Care* — use `MANUSCRIPT_TRACKA_JIC_ANNMED_v60.md`.
