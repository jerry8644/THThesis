#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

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
    std::uint32_t workers,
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
    // This pass intentionally preserves the established floating-point
    // accumulation order. These sums are Research Result Data.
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
    }

    const auto worker_count = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(workers, std::max<std::uint64_t>(count, 1))
    );
    const std::uint64_t chunk_size =
        count == 0 ? 0 : (count + worker_count - 1) / worker_count;
    std::vector<std::vector<std::uint64_t>> worker_histograms(
        worker_count,
        std::vector<std::uint64_t>(edge_count - 1, 0)
    );
    std::vector<std::uint64_t> worker_overflows(worker_count, 0);
    std::vector<double> worker_maxima(worker_count, 0.0);
    std::vector<std::thread> threads;
    threads.reserve(worker_count);
    for (std::uint32_t worker = 0; worker < worker_count; ++worker) {
        const std::uint64_t begin =
            static_cast<std::uint64_t>(worker) * chunk_size;
        const std::uint64_t end = std::min(count, begin + chunk_size);
        threads.emplace_back([&, worker, begin, end]() {
            auto& local_histogram = worker_histograms[worker];
            auto& local_overflow = worker_overflows[worker];
            auto& local_maximum = worker_maxima[worker];
            for (
                std::uint64_t position = begin;
                position < end;
                ++position
            ) {
                const float difference =
                    candidate[position] - reference[position];
                const double absolute = static_cast<double>(
                    std::fabs(difference)
                );
                local_maximum = std::max(local_maximum, absolute);
                if (absolute >= histogram_edges[edge_count - 1]) {
                    ++local_overflow;
                }
                if (absolute > histogram_edges[edge_count - 1]) {
                    continue;
                }
                std::uint64_t bin = 0;
                if (absolute >= histogram_edges[1]) {
                    const double decades =
                        std::log10(absolute)
                        - std::log10(histogram_edges[1]);
                    bin = static_cast<std::uint64_t>(
                        std::floor(decades * 10.0)
                    ) + 1;
                }
                if (bin >= edge_count - 1) {
                    bin = edge_count - 2;
                }
                while (bin > 0 && absolute < histogram_edges[bin]) {
                    --bin;
                }
                while (
                    bin + 1 < edge_count - 1
                    && absolute >= histogram_edges[bin + 1]
                ) {
                    ++bin;
                }
                ++local_histogram[bin];
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    double max_abs = 0.0;
    std::uint64_t overflow = 0;
    for (std::uint32_t worker = 0; worker < worker_count; ++worker) {
        max_abs = std::max(max_abs, worker_maxima[worker]);
        overflow += worker_overflows[worker];
        for (std::uint64_t bin = 0; bin < edge_count - 1; ++bin) {
            histogram[bin] += worker_histograms[worker][bin];
        }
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
