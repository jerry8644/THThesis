// Fused CPU implementation of core.bounded_add. No fast-math or contraction.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

struct Audit {
    uint64_t elements;
    uint64_t zero_elements;
    uint64_t repaired_elements;
    double max_actual_error;
    double max_actual_error_residual;
    int status;
};

static double residual(double stored, double base, double difference) {
    const double negative_base = -base;
    const double virtual_part = difference - stored;
    return (stored - (difference - virtual_part)) + (negative_base - virtual_part);
}

static bool exceeds(double stored, double base, double difference, double epsilon) {
    const double magnitude = std::abs(difference);
    if (magnitude > epsilon) return true;
    if (magnitude != epsilon) return false;
    const double lo = residual(stored, base, difference);
    return (difference > 0 && lo > 0) || (difference < 0 && lo < 0);
}

static Audit run_part(const float* original, float* output, const int8_t* signs,
                      int scalar_sign, double epsilon, size_t begin, size_t end) {
    Audit audit{static_cast<uint64_t>(end - begin), 0, 0, -1.0, 0.0, 0};
    for (size_t i = begin; i < end; ++i) {
        const float input = original[i];
        if (!std::isfinite(input)) {
            audit.status = 1;
            continue;
        }
        const double base = static_cast<double>(input);
        const int sign = signs ? signs[i] : scalar_sign;
        if (sign != 1 && sign != -1) {
            audit.status = std::max(audit.status, 4);
            continue;
        }
        float stored = static_cast<float>(base + epsilon * sign);
        double stored64 = static_cast<double>(stored);
        double difference = stored64 - base;
        if (exceeds(stored64, base, difference, epsilon)) {
            ++audit.repaired_elements;
            stored = std::nextafter(stored, input);
            stored64 = static_cast<double>(stored);
            difference = stored64 - base;
        }
        output[i] = stored;
        if (!std::isfinite(stored) || exceeds(stored64, base, difference, epsilon))
            audit.status = std::max(audit.status, 2);
        if (difference * sign < 0)
            audit.status = std::max(audit.status, 3);
        if (difference == 0) ++audit.zero_elements;
        const double magnitude = std::abs(difference);
        if (magnitude >= audit.max_actual_error) {
            // np.sign returns zero for either signed zero.
            const double direction = (difference > 0) ? 1.0 : ((difference < 0) ? -1.0 : 0.0);
            const double low = residual(stored64, base, difference) * direction;
            if (magnitude > audit.max_actual_error || low > audit.max_actual_error_residual) {
                audit.max_actual_error = magnitude;
                audit.max_actual_error_residual = low;
            }
        }
    }
    return audit;
}

extern "C" int bounded_add_f32(const float* original, float* output,
                                const int8_t* signs, int scalar_sign,
                                double epsilon, size_t count, unsigned thread_count,
                                Audit* result) {
    if (!std::isfinite(epsilon) || epsilon < 0 || !count) return 5;
    try {
        // Small arrays do not benefit from creating workers.
        thread_count = std::max(1u, std::min(thread_count, static_cast<unsigned>(
            std::min<size_t>(count, 256))));
        if (thread_count == 1) {
            *result = run_part(original, output, signs, scalar_sign, epsilon, 0, count);
            return result->status;
        }
        std::vector<Audit> audits(thread_count);
        std::vector<std::thread> workers;
        workers.reserve(thread_count - 1);
        // Joining before propagating a construction error avoids std::terminate.
        try {
            for (unsigned t = 1; t < thread_count; ++t) {
                workers.emplace_back([&, t]() {
                    audits[t] = run_part(original, output, signs, scalar_sign, epsilon,
                                         count * t / thread_count, count * (t + 1) / thread_count);
                });
            }
            audits[0] = run_part(original, output, signs, scalar_sign, epsilon, 0, count / thread_count);
        } catch (...) {
            for (auto& worker : workers) worker.join();
            throw;
        }
        for (auto& worker : workers) worker.join();
        Audit combined{0, 0, 0, -1.0, 0.0, 0};
        for (const auto& audit : audits) {
            combined.elements += audit.elements;
            combined.zero_elements += audit.zero_elements;
            combined.repaired_elements += audit.repaired_elements;
            combined.status = std::max(combined.status, audit.status);
            if (audit.max_actual_error > combined.max_actual_error ||
                (audit.max_actual_error == combined.max_actual_error &&
                 audit.max_actual_error_residual > combined.max_actual_error_residual)) {
                combined.max_actual_error = audit.max_actual_error;
                combined.max_actual_error_residual = audit.max_actual_error_residual;
            }
        }
        *result = combined;
        return combined.status;
    } catch (...) {
        return 6;
    }
}
