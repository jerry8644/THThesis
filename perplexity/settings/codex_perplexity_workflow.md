# Codex and Perplexity Collaboration Workflow

This folder is the no-Perplexity-API handoff surface between Codex and local Perplexity.

## Roles

Codex:

- writes the research job,
- explains what to find and why,
- defines IEEE/ACM-only constraints,
- defines what Perplexity must return,
- later verifies Perplexity's returned evidence and any PDFs obtained separately.

Perplexity:

- runs in Research mode,
- uses Academic sources,
- uses the THThesis Perplexity Space instructions,
- chooses its own search strategy,
- only treats IEEE Xplore and ACM Digital Library papers as candidates.

## Handoff Paths

Codex writes jobs here:

```text
/Users/jerry/Desktop/THThesis/perplexity/jobs/
```

Perplexity writes reports here:

```text
/Users/jerry/Desktop/THThesis/perplexity/results/
```

PDFs obtained separately go here:

```text
/Users/jerry/Desktop/THThesis/papers/manual/
```

## Perplexity Run Settings

Use these settings for every job:

- Mode: Research
- Sources / source focus: Academic
- Space instructions: `/Users/jerry/Desktop/THThesis/perplexity/space/THThesis_search_rules.md`
- Filesystem connector: enable access to `perplexity/results/` and `papers/manual/`
- Candidate boundary: IEEE Xplore and ACM Digital Library only

## Current Integration State

This workflow intentionally does not use the Perplexity API. Codex and Perplexity communicate through manual paste and shared folders:

1. Codex creates a job file under `perplexity/jobs/`.
2. The user opens local Perplexity.
3. The user selects Research mode and Academic sources.
4. The user pastes the job file content into the THThesis Perplexity Space.
5. Perplexity returns a report and any readable text evidence through filesystem connector.
6. Codex reads the returned report and PDFs for thesis analysis.
