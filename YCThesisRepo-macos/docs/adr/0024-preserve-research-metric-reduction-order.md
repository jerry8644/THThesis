# Preserve research metric reduction order

Formal Evidence Path optimizations will retain the existing accumulation order for every Order-Sensitive Research Metric. Work whose result is order-independent, such as fixed-point element evaluation, histogram counts, and maxima, may be parallelized only when the stored reference values remain exactly unchanged; a faster tolerance-equivalent reduction is rejected because performance work must not alter Research Result Data.

## Consequences

The formal evaluator may leave some floating-point reduction work single-threaded even when parallel reduction would be faster. Every optimized path must compare its complete Research Result Data against the accepted reference, and failure of exact equality blocks adoption rather than weakening the invariant.
