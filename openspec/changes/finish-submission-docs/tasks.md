# Tasks

## 1. Matrix row B.4

- [x] 1.1 Rewrite row B.4 of `docs/planning/requirements-matrix.md` to the 6-cell pattern (design decision 5). The requirement reads "Lượng tử đều: MSE = Δ²/12; \|wᵀx − ŵᵀx\| ≤ (Δ/2)‖x‖₁; vì sao outlier làm tăng sai số". Keep the existing evidence text, then "Có bằng chứng", then "Claude viết / Tùng rà", then "☐". Verify: `awk -F'|' '/^\| B\.[1-6] /{print NF}' docs/planning/requirements-matrix.md` prints the same number for all six rows, and that number matches the header row of the Part B table. Count escaped `\|` by hand: they must not be read as cell separators.

## 2. Data access and terms

- [x] 2.1 Re-read the `User-agent: *` section of the robots.txt of `github.com`, `people.eecs.berkeley.edu`, `huggingface.co` and `vi.wikisource.org`, one request each. Verify that the rules match design.md "Context". If any rule differs, update design.md first and use the new rule in 2.2–2.3.
- [x] 2.2 Append an "**Access.**" paragraph to the "Distribution and licence" section of each datasheet (design decisions 1 and 3), giving the one command or request, the source's pinned version, the robots.txt rule and the date read (2026-12-03), and stating that no crawling was done. VNHSGE: one shallow `git clone` over Git's HTTP protocol, no web pages scraped. MMLU: one file, `/~hendrycks/` not disallowed, crawl-delay 10 not reached. Daily Oracle: one file at revision `455b35b`, `Allow: /`. Verify: `grep -c '^\*\*Access\.\*\*' docs/datasheet_*.md` gives 1 per file, and each paragraph sits between "## Distribution and licence" and "## Maintenance".
- [x] 2.3 In `README.md` under "Tiny Transformer", add `-A "machineLearningProject-coursework/1.0 (curl)"` to the Wikisource `curl` command. After it, add a short note (design decision 2): the text is public domain (Nguyễn Du, died 1820); it is one scripted request, not a crawl; `/w/` is disallowed for crawlers in Wikisource's robots.txt (read 2026-12-03); the descriptive User-Agent follows the Wikimedia User-Agent policy. Verify: run the updated pipeline once into the scratchpad and `cmp` the result with `data/raw/truyen_kieu.txt`. They must be identical. If they differ, report the difference and do not overwrite the data file.
- [x] 2.4 Update the matrix row "Tuân thủ điều khoản nguồn, robots.txt, tốc độ truy cập": evidence "Mục *Access* trong 3 datasheet; ghi chú Truyện Kiều trong `README.md`; robots.txt đọc 03/12/2026; không cào web, mỗi nguồn một lần tải". Status "Có bằng chứng". Verify that the row still has the same cell count as its table header.

## 3. Defence checklist

- [x] 3.1 Create `docs/notes/checklist_bao_ve.md` in Vietnamese (design decision 4):
  - an opening line saying it is a revision aid and that `report/main.pdf` is authoritative;
  - sections "Bằng", "Tùng" and "Tuấn", using the owner mapping in design.md "Context";
  - per item, 2–4 questions with answers of 1–3 sentences and a `Nguồn:` pointer (report section, or `results/…` file), and the matrix's "Câu tự kiểm" questions included verbatim;
  - D.3/D.5 answered once under Bằng and pointed to from Tuấn;
  - a final "Hỏi thầy" section: the 20 scores for C.4, whether practice papers count towards 3,000 questions (only 2,989 official/illustrative), and the real deadline.

  Verify: every item A.1–A.4, B.1–B.6, C.1–C.4 and D.1–D.5 appears as a heading (`grep -oE '^### [A-D]\.[0-9]' docs/notes/checklist_bao_ve.md | sort -u | wc -l` gives 19).
- [x] 3.2 Make sure the answers for C.4 and D.1 state their limits: C.4 numbers are illustrative, and D.1 difficulty is empirical, not official. Verify both by `grep` for "minh họa" and "thực nghiệm" in the file.
- [x] 3.3 Cross-check every number in the checklist against the source it names (report `.tex` or `results/` file). Verify by listing each number with its source line in the apply summary. There must be no number without a source.

## 4. Record

- [x] 4.1 Append "03/12/2026 (B.4 sửa bảng; truy cập dữ liệu; checklist bảo vệ)" to the "Cập nhật ngày" line of the matrix, and add `docs/notes/checklist_bao_ve.md` as a pointer in the "Câu tự kiểm" section. Verify with `git diff --stat`: only the six files listed in proposal.md "Impact" changed, and nothing under `report/`, `src/` or `notebooks/`.

## Workflow follow-up

- Commit the six files when the user asks.
- The group still has to: send C.4's 20 scores to the report once the instructor provides them, read and confirm Phụ lục 3 then remove its "cần xác nhận" line and rebuild `main.pdf`, tick *Hiểu* after self-testing with the checklist, and ask the instructor the "Hỏi thầy" questions.
- Archive the change after review.
