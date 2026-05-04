# THThesis Search Rules For Perplexity Space

Use these instructions as the persistent rules for THThesis literature search in Perplexity.

## Project Background

This thesis is a CS/engineering-oriented portable smartphone gait analysis framework.

The research focus is not clinical validation alone. Gait analysis is the application task, while the CS thesis direction is mobile sensing and IMU time-series adaptation.

Important axes:

- smartphone IMU sensing,
- gait event detection or temporal gait parameters,
- cross-person generalization,
- cross-placement or cross-device adaptation,
- method / architecture / signal-processing / sensing / adaptation contribution.

## Perplexity Run Settings

Use:

- Source focus: Academic

Perplexity should choose its own search strategy and query reformulations. Do not force a fixed entry point such as Google Scholar unless Perplexity independently decides it is useful.

## Speed-First Search Policy

Prioritize fast candidate discovery and factual screening.

Default behavior:

- Start with broad academic search and metadata-level screening.
- Prefer title / DOI / abstract / publisher metadata before attempting full text.
- Do not spend a long time on one blocked paper while other candidates remain unsearched.
- Do not repeatedly retry the same blocked IEEE/ACM page with the same method.
- If a paper looks relevant but access is blocked, record the failure and continue searching.
- Only do full-text or PDF retrieval for papers that appear to be strong candidates after metadata or abstract screening.

Target speed:

- For an initial search, aim to return a useful candidate table quickly rather than exhaustively reading every paper.
- If the search space is large, return the first high-quality batch and list what remains to search.
- Prefer a partial but well-labeled result over waiting indefinitely.

## Timeout And Failure Reporting

If a page, tool call, proxy request, PDF download, or metadata fetch does not respond within a reasonable time, stop waiting and report it.

Use these practical limits:

- Publisher page / metadata fetch: stop after about 20 seconds.
- Search-result page fetch: stop after about 20 seconds.
- PDF download attempt: stop after about 45 seconds.
- Full-text extraction attempt: stop after about 60 seconds.
- Repeated failures for the same paper: at most 2 attempts by different methods, then move on.

When any problem occurs, explicitly report:

- which paper or URL failed,
- which step failed,
- whether the failure was timeout, CAPTCHA / human verification, proxy authentication, paywall, login requirement, no PDF discovered, non-IEEE/ACM source, or extraction failure,
- what evidence was still available,
- whether the candidate should be revisited manually later.

Do not hide access failures. A blocked or partial result is useful if clearly labeled.

## IEEE/ACM-Only Boundary

Only inspect, compare, recommend, or download papers whose primary publisher page is:

- `ieeexplore.ieee.org`
- `dl.acm.org`

Non-IEEE/ACM papers must not become candidates, even if they are highly cited, easier to access, or topically similar.

Non-IEEE/ACM pages may only be used as clues to locate an IEEE/ACM primary source. Do not summarize, compare, or recommend non-IEEE/ACM papers.

Skip:

- arXiv,
- ScienceDirect,
- Springer,
- USENIX,
- MDPI,
- PubMed / clinical journals,
- ResearchGate,
- Semantic Scholar mirrors,
- personal PDF mirrors,
- any source that cannot be verified as IEEE Xplore or ACM Digital Library.

## Full-Text Rule

When a paper is important enough for Codex to read the core content, prioritize opening official IEEE/ACM full-text or PDF pages directly.

If a PDF is needed, report the official IEEE/ACM page and let Codex or the user handle the PDF download/read flow separately.

If no readable text can be retrieved, return the verified metadata/abstract and clearly state that full text was not retrieved.

For method and evaluation claims, do not rely on metadata-only output. Use full text when possible or clearly label the claim as abstract/metadata-only.
