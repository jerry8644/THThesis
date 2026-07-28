#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" int accumulate_error_metrics(
    const float* candidate,
    const float* reference,
    std::uint64_t count,
    const double* histogram_edges,
    std::uint64_t edge_count,
    double* sums,
    double* maximum,
    std::uint64_t* histogram,
    std::uint64_t* histogram_overflow,
    std::uint64_t* bad_index
) {
    if (edge_count < 2) {
        return 2;
    }
    double sum_abs = 0.0;
    double sum_squared_error = 0.0;
    double sum_reference_squared = 0.0;
    double sum_candidate_squared = 0.0;
    double sum_cross_product = 0.0;
    double max_abs = 0.0;
    std::uint64_t overflow = 0;

    for (std::uint64_t position = 0; position < count; ++position) {
        const float candidate_value = candidate[position];
        const float reference_value = reference[position];
        if (
            !std::isfinite(candidate_value)
            || !std::isfinite(reference_value)
        ) {
            *bad_index = position;
            return 1;
        }
        const float difference = candidate_value - reference_value;
        const float absolute = std::fabs(difference);
        const float squared_error = difference * difference;
        const float reference_squared =
            reference_value * reference_value;
        const float candidate_squared =
            candidate_value * candidate_value;
        const float cross_product =
            candidate_value * reference_value;
        sum_abs += static_cast<double>(absolute);
        sum_squared_error += static_cast<double>(squared_error);
        sum_reference_squared += static_cast<double>(reference_squared);
        sum_candidate_squared += static_cast<double>(candidate_squared);
        sum_cross_product += static_cast<double>(cross_product);
        max_abs = std::max(max_abs, static_cast<double>(absolute));

        if (static_cast<double>(absolute) >= histogram_edges[edge_count - 1]) {
            ++overflow;
        }
        if (static_cast<double>(absolute) > histogram_edges[edge_count - 1]) {
            continue;
        }
        const double absolute_double = static_cast<double>(absolute);
        std::uint64_t bin = 0;
        if (absolute_double >= histogram_edges[1]) {
            const double decades =
                std::log10(absolute_double)
                - std::log10(histogram_edges[1]);
            bin = static_cast<std::uint64_t>(
                std::floor(decades * 10.0)
            ) + 1;
        }
        if (bin >= edge_count - 1) {
            bin = edge_count - 2;
        }
        while (bin > 0 && absolute_double < histogram_edges[bin]) {
            --bin;
        }
        while (
            bin + 1 < edge_count - 1
            && absolute_double >= histogram_edges[bin + 1]
        ) {
            ++bin;
        }
        ++histogram[bin];
    }

    sums[0] = sum_abs;
    sums[1] = sum_squared_error;
    sums[2] = sum_reference_squared;
    sums[3] = sum_candidate_squared;
    sums[4] = sum_cross_product;
    *maximum = max_abs;
    *histogram_overflow = overflow;
    return 0;
}
