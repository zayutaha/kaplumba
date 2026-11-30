# Academic answer page token sample — exploratory results

## Result

The exploratory set contains **14 measured public pages from 10 sites**. It spans school and college-level material and five subject families: mathematics, physics, chemistry, humanities/history, and computing. The full page text fits within 500, 750, 1,000, 1,250, 1,500, and 2,000 tokens on respectively **1/14 (7.1%), 1/14 (7.1%), 2/14 (14.3%), 2/14 (14.3%), 4/14 (28.6%), and 4/14 (28.6%)** pages.

These are **full cleaned page** token counts, measured through the end of each extracted page. They are not counts to the end of the first answer on a multi-answer page. That choice is conservative for short answers but makes the set unsuitable for selecting the per-answer read cap. It also does not satisfy the specification’s minimum 60-page sample. I therefore **cannot recommend a per-page token cap from this evidence**, and the results do not support a 1,000-token cap.

## Method

- Queried public web pages, then fetched each candidate through the same `studio_tools.fetch` cleaner used by Studio’s `read_page` path. PDFs were excluded because this path does not return PDF text.
- For each included page, requested the complete cleaned page with a 100,000-character fetch limit, then sent that returned text to the already-running Inkling tokenizer endpoint at `http://127.0.0.1:9321/tokenize` with `add_special=false`.
- Counted the returned token IDs. No completion or model generation request was made.
- Saved only metadata, URLs, counts, and inclusion notes. No solution text was copied into the evidence files.

## Sample composition

| Site | Pages | Subject families represented |
| --- | ---: | --- |
| BYJU'S | 3 | Mathematics, physics, chemistry |
| LearnCBSE | 1 | Humanities/history |
| Tiwari Academy | 2 | Chemistry, physics |
| Vedantu | 1 | Physics |
| AglaSem | 1 | Chemistry |
| Sarthaks | 1 | Physics |
| Math Only Math | 1 | Mathematics |
| Paul's Online Math Notes / Lamar University | 1 | Mathematics |
| GeeksforGeeks | 2 | Computing |
| Chemguide | 1 | Chemistry |
| **Total** | **14** | **5 families** |

Level coverage is 11 school pages and 3 pages classified as college/college-level. GeeksforGeeks does not label a course level; its two pages are marked “college-level computing” as an inference from the material, so college coverage is especially weak.

## Full-page fit at token thresholds

| Maximum tokens | Pages whose entire cleaned page fits | Share |
| ---: | ---: | ---: |
| 500 | 1 / 14 | 7.1% |
| 750 | 1 / 14 | 7.1% |
| 1,000 | 2 / 14 | 14.3% |
| 1,250 | 2 / 14 | 14.3% |
| 1,500 | 4 / 14 | 28.6% |
| 2,000 | 4 / 14 | 28.6% |

The four pages at or below 2,000 tokens came from four sites. Neither page coverage nor site coverage reaches the 90%-overall and majority-of-sites criteria at any required threshold.

## Distributions and caveats

The measured full-page counts range from **486 to 22,928 tokens**; median is **4,045.5 tokens**. This is a heterogeneous page-size distribution, not a distribution of single worked-answer sizes. Chapter pages contain multiple questions and answers plus titles, headings, and page framing, so their full-page counts can be much larger than the prefix needed for one answer. Conversely, a page can contain only short or incomplete answers. Counting the page end avoids guessing where a solution ends, but cannot answer the intended per-answer question.

The sample is small and skewed toward Indian Class 12 textbook solution pages. There is only one explicit humanities page and very little college-level coverage. Search engines and Studio’s page fetcher also disagreed about availability: Shaalaa and Brainly pages returned HTTP 403 through the read-page fetcher; Study.com homework pages returned HTTP 403; Meritnation did not resolve; Toppr could not be verified by the fetcher. Those sources were not counted. A LearnCBSE English URL returned 404, and a Selfstudys URL resolved to unrelated content, so neither was counted. A Math Only Math request timed out once and succeeded on retry. These were access/selection outcomes, not token measurements.

## Decision

Do not set the product’s per-answer token cap from this exploratory sample. To meet the research requirement, collect at least 60 answer-level samples across at least 10 sites, with each text prefix ending at a manually verified complete question-and-answer/steps boundary. The sample needs more college pages and subject diversity. Until then, a fixed value such as 1,000 tokens would be unsupported; continuation reads remain necessary.
