# Proposal

## Why

The explore session on 2026-12-03 checked `docs/planning/requirements-matrix.md` against the repo. All of Parts A, B and D, plus C.1–C.3, have evidence. What is left is either blocked on people (C.4 needs the instructor's 20 scores; Phụ lục 3 needs the group's sign-off; the 3,000-question and deadline questions need the instructor) or is small documentation work that Claude can do now:

1. Row B.4 of the matrix is a broken table row: the requirement cell is cut at `\|` and the row has two extra cells (`Chưa làm | Tùng`), so it renders with the wrong columns.
2. The general requirement "Tuân thủ điều khoản nguồn, robots.txt, tốc độ truy cập" is still "Một phần". The licences are already in each datasheet's "Distribution and licence" section. What is missing is a statement of *how* each file was fetched and whether that respects the host's robots.txt and rate limits.
3. Nobody has ticked the *Hiểu* column, and Parts B and C were written by Claude. The defence is oral, so the group needs a checklist of the likely questions with short answers they can learn from.

This change does that documentation work. It does not touch C.4, Phụ lục 3 or the matrix's "decide/ask the instructor" list, because those need human input.

## What Changes

- Fix row B.4 of `docs/planning/requirements-matrix.md` so it has the same 6 columns as the header and states the full B.4 requirement.
- Add one "Access" paragraph to the "Distribution and licence" section of each of the three datasheets (`docs/datasheet_vnhsge.md`, `docs/datasheet_mmlu.md`, `docs/datasheet_dailyoracle.md`). It says the file came from one pinned download, not a crawl, and records the host's robots.txt rule as checked on 2026-12-03.
- Add a source and licence note for the Truyện Kiều text under "Tiny Transformer" in `README.md`. The text is public domain and comes from one Wikisource request. Add a generic `User-Agent` to that `curl` command, as Wikimedia's User-Agent policy asks of scripts.
- Update the matrix row "Tuân thủ điều khoản nguồn…" to "Có bằng chứng", pointing at the datasheets and the README, and update the "Cập nhật ngày" line.
- Add `docs/notes/checklist_bao_ve.md` (in Vietnamese). For each item A.1–D.5 it gives the likely defence questions with short answers, grouped by the member named in the matrix's *Làm / rà* column. Each answer points to the report section or result file it is taken from. It ends with the questions the group still has to ask the instructor.

Out of scope:
- C.4 numbers, which stay illustrative until the instructor sends them.
- Phụ lục 3 sign-off, and ticking the *Hiểu* column. Only the group can do these.
- The empty untracked `grptzero.md`.
- Any code, notebook or report (`.tex`) change. Because the report does not change, `main.pdf` is not rebuilt.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None. This change edits documentation only, so no spec-level behaviour changes (`skip_specs: true`).

## Impact

- Edited: `docs/planning/requirements-matrix.md` (tracked), `docs/datasheet_vnhsge.md`, `docs/datasheet_mmlu.md`, `docs/datasheet_dailyoracle.md`, `README.md`.
- New: `docs/notes/checklist_bao_ve.md`.
- No code, data or report change. No heavy runs. The only network use is re-reading four `robots.txt` files to confirm the rules recorded in design.md.
