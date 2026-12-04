# Design

## Context

See proposal.md for the motivation. The facts below were checked on 2026-12-03 and are what the edits record.

**How each file is fetched** (from `README.md` and `reproduce.sh`):

| Source | Command | Requests |
|---|---|---|
| VNHSGE | `git clone --depth 1 https://github.com/Xdao85/VNHSGE.git` | one shallow clone |
| MMLU | `curl -L https://people.eecs.berkeley.edu/~hendrycks/data.tar` | one file |
| Daily Oracle | `curl -L https://huggingface.co/datasets/agentic-learning-ai-lab/daily-oracle/resolve/455b35b…/mc_questions_….csv` | one file, pinned revision |
| Truyện Kiều (tiny Transformer only) | `curl -sG https://vi.wikisource.org/w/index.php?title=Truyện Kiều&action=raw` | one page |

**robots.txt, `User-agent: *` section, read on 2026-12-03:**

- `github.com`: no crawl-delay in the `*` section (the `Crawl-delay: 1` lines belong to named bots); it disallows web paths such as `/*/raw/`, `/*/tree/`, `*/tarball/`, `*/.git/` and `/*.git$`. `git clone` goes through the Git smart-HTTP endpoint (`<repo>.git/info/refs`, `git-upload-pack`). That is GitHub's documented way to get a public repository, and robots.txt is written for web crawlers, not for it.
- `people.eecs.berkeley.edu`: `Crawl-delay: 10`. It disallows only CMS folders (`/includes/`, `/misc/`, `/modules/`, …). `/~hendrycks/` is allowed.
- `huggingface.co`: `Allow: /`.
- `vi.wikisource.org`: disallows `/w/` and `/api/` for crawlers. Our one `index.php?action=raw` request falls under `/w/`. Wikimedia's robots.txt keeps crawlers away from dynamic pages. Scripted access is covered instead by the Wikimedia User-Agent policy, which asks scripts to send a descriptive `User-Agent`. Our command sends curl's default one.

**Licences** are already in each datasheet's "Distribution and licence" section: VNHSGE has no licence file and is used for research without redistribution, MMLU is MIT, and Daily Oracle is CC-BY-4.0. The report's Phụ lục 1 table already has a "Giấy phép" row. The Truyện Kiều text (Nguyễn Du, died 1820) is public domain. It is not described anywhere in the repo yet.

**Matrix row B.4** today reads `| B.4 | Lượng tử đều: MSE = Δ²/12; \| <evidence> | Có bằng chứng | Claude viết / Tùng rà | Chưa làm | Tùng | ☐ |`. That is 8 cells, but the header has 6. The rows B.1–B.6 that are correct use the pattern `| ID | requirement | evidence | Có bằng chứng | Claude viết / X rà | ☐ |`.

**Checklist sources**: the matrix's "Câu tự kiểm" section (3 "why" questions for A.1, A.2/B.1, A.3/B.4/C.2, A.4/B.2/B.3, B.5/C.1, B.6/D.3), the report sections `report/sections/phan_{a,b,c,d}.tex`, and the result files in `results/`. Owners come from the matrix's *Làm / rà* column: Bằng (A.1, A.2, B.1, B.6, C.4, D.3, D.5), Tùng (A.3, A.4, B.2–B.4, C.2, D.4), Tuấn (B.5, C.1, C.3, D.1, D.2, D.3, D.5).

## Goals / Non-Goals

**Goals:**
- Every statement added about access or licences can be traced to a command in the repo or a robots.txt line read on a stated date.
- Every checklist answer is taken from the report or a results file, and names that file. No answer is new mathematics.

**Non-Goals:**
- Changing how data is downloaded beyond the Wikisource User-Agent.
- Rebuilding `report/main.pdf`.
- Adding the access note to the report's Phụ lục 1. The table there already summarises licences, and the full datasheets are cited from it.

## Decisions

1. **Where the access note goes.** Add one "Access." paragraph at the end of each datasheet's "Distribution and licence" section, in English like the rest of the datasheet.
   - Why: this is the section a reader checks for terms of use, and it keeps one place per dataset.
   - Rejected: a new section, which would break the Gebru template's order; and a new report row, which would mean editing `.tex` and rebuilding the PDF for one line.
2. **Wikisource: say it plainly, and fix the command.** The README note will say that `/w/` is disallowed for crawlers, that this is a single scripted request rather than a crawl, and that it sends a descriptive `User-Agent` as the Wikimedia policy asks. Add `-A "machineLearningProject-coursework/1.0 (curl)"` to the README command.
   - The User-Agent is generic and carries no personal contact details.
   - Rejected: leaving the command as it is (an honest note that also says "we did not follow the policy" is weaker); and switching to `api.php`, which sits under the same disallowed `/w/` and changes nothing.
   - The downloaded text is unchanged, so `data/raw/truyen_kieu.txt` and the tiny models do not need rebuilding.
3. **GitHub: name the protocol.** The VNHSGE note will say that the data came from one shallow `git clone` through Git's HTTP protocol, which robots.txt does not govern, and that no web pages were scraped.
   - Rejected: claiming "robots.txt allows it", which overstates it, because `/*.git$` is listed.
4. **Checklist format.** Write a Vietnamese markdown file, with one section per member, then one subsection per item. Each subsection has 2–4 questions, each with an answer of 1–3 sentences and a `Nguồn:` pointer. A final section, "Hỏi thầy", lists C.4's 20 scores, the 3,000-question question, and the deadline.
   - Bằng and Tuấn share D.3/D.5. Those items go under both people, with the answer written once under Bằng and pointed to from Tuấn's section.
   - Why per member: the defence asks each person about their own part.
   - Rejected: one list ordered A→D, which makes each person hunt for their part.
5. **Matrix edits.** Fix B.4 to the 6-cell pattern with the full requirement, writing `\|w·x − ŵ·x\| ≤ (Δ/2)‖x‖₁` with escaped pipes. Set the "Tuân thủ…" row to "Có bằng chứng" with pointers. Append "03/12/2026 (B.4 sửa bảng; truy cập dữ liệu; checklist bảo vệ)" to "Cập nhật ngày". The *Hiểu* column stays as it is.

## Risks / Trade-offs

- [The robots.txt files change after 2026-12-03] → Every note states the date it was read.
- [A checklist answer drifts from the report] → Each answer names its source, and task 3.3 cross-checks every number in it against that source.
- [The group reads the checklist instead of the report] → The checklist says at the top that it is a revision aid and that the report is authoritative.
- [The Wikisource `User-Agent` change is untested] → Task 2.3 runs the command once and checks that the output matches the existing `data/raw/truyen_kieu.txt` byte for byte. That is one request.
