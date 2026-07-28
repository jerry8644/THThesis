#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace {

using i128 = __int128_t;

struct HermiteValue {
    float output;
    std::int64_t output_int;
    std::uint64_t remainder_int;
};

i128 floor_div(i128 numerator, i128 denominator, i128* remainder) {
    i128 quotient = numerator / denominator;
    i128 modulus = numerator % denominator;
    if (modulus < 0) {
        --quotient;
        modulus += denominator;
    }
    *remainder = modulus;
    return quotient;
}

int evaluate_value(
    float input,
    std::int64_t scale_in,
    std::int64_t scale_step,
    std::int64_t bias,
    const std::int64_t* value_left,
    const std::int64_t* slope_left,
    const std::int64_t* value_right,
    const std::int64_t* slope_right,
    std::uint64_t lut_rows,
    HermiteValue* evaluated
) {
    const i128 step = static_cast<i128>(scale_step);
    const i128 step_squared = step * step;
    const i128 step_cubed = step_squared * step;
    const i128 step_fourth = step_cubed * step;
    const i128 domain_width =
        static_cast<i128>(lut_rows) * static_cast<i128>(scale_step);
    const double value = static_cast<double>(input);
    if (!std::isfinite(value)) {
        return 2;
    }
    const auto quantized = static_cast<std::int64_t>(
        std::nearbyint(value * static_cast<double>(scale_in))
    );
    const i128 shifted =
        static_cast<i128>(quantized) + static_cast<i128>(bias);
    if (shifted < 0 || shifted >= domain_width) {
        return 1;
    }
    const auto row = static_cast<std::uint64_t>(
        shifted / static_cast<i128>(scale_step)
    );
    const i128 offset = shifted % static_cast<i128>(scale_step);
    const i128 offset_squared = offset * offset;
    const i128 offset_cubed = offset_squared * offset;

    const i128 h00 =
        2 * offset_cubed
        - 3 * offset_squared * step
        + step_cubed;
    const i128 h01 =
        -2 * offset_cubed
        + 3 * offset_squared * step;
    const i128 h10 =
        offset_cubed
        - 2 * offset_squared * step
        + offset * step_squared;
    const i128 h11 =
        offset_cubed
        - offset_squared * step;

    const i128 rhs =
        static_cast<i128>(value_left[row]) * step * h00
        + static_cast<i128>(value_right[row]) * step * h01
        + static_cast<i128>(slope_left[row]) * h10
        + static_cast<i128>(slope_right[row]) * h11;
    i128 remainder = 0;
    const i128 quotient = floor_div(rhs, step_fourth, &remainder);
    if (
        quotient < std::numeric_limits<std::int64_t>::min()
        || quotient > std::numeric_limits<std::int64_t>::max()
    ) {
        return 3;
    }

    const auto result = static_cast<std::int64_t>(quotient);
    evaluated->output_int = result;
    evaluated->remainder_int = static_cast<std::uint64_t>(remainder);
    evaluated->output = static_cast<float>(
        static_cast<double>(result) / static_cast<double>(scale_in)
    );
    return 0;
}

}  // namespace

extern "C" int evaluate_hermite_fixed(
    const float* input,
    std::uint64_t count,
    std::int64_t scale_in,
    std::int64_t scale_step,
    std::int64_t bias,
    const std::int64_t* value_left,
    const std::int64_t* slope_left,
    const std::int64_t* value_right,
    const std::int64_t* slope_right,
    std::uint64_t lut_rows,
    float* output,
    std::int64_t* output_int,
    std::uint64_t* remainder_int,
    std::uint64_t* bad_index
) {
    for (std::uint64_t position = 0; position < count; ++position) {
        HermiteValue evaluated{};
        const int status = evaluate_value(
            input[position],
            scale_in,
            scale_step,
            bias,
            value_left,
            slope_left,
            value_right,
            slope_right,
            lut_rows,
            &evaluated
        );
        if (status != 0) {
            *bad_index = position;
            return status;
        }
        output[position] = evaluated.output;
        output_int[position] = evaluated.output_int;
        remainder_int[position] = evaluated.remainder_int;
    }
    return 0;
}

extern "C" int evaluate_hermite_model(
    const float* input,
    std::uint64_t count,
    std::int64_t scale_in,
    std::int64_t scale_step,
    std::int64_t bias,
    const std::int64_t* value_left,
    const std::int64_t* slope_left,
    const std::int64_t* value_right,
    const std::int64_t* slope_right,
    std::uint64_t lut_rows,
    float* output,
    std::uint32_t workers,
    std::uint64_t* bad_index
) {
    if (count == 0) {
        return 0;
    }
    const auto worker_count = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(workers, count)
    );
    const std::uint64_t chunk_size =
        (count + worker_count - 1) / worker_count;
    std::vector<int> statuses(worker_count, 0);
    std::vector<std::uint64_t> bad_indices(worker_count, count);
    std::vector<std::thread> threads;
    threads.reserve(worker_count);
    for (std::uint32_t worker = 0; worker < worker_count; ++worker) {
        const std::uint64_t begin =
            static_cast<std::uint64_t>(worker) * chunk_size;
        const std::uint64_t end = std::min(count, begin + chunk_size);
        threads.emplace_back([&, worker, begin, end]() {
            for (std::uint64_t position = begin; position < end; ++position) {
                HermiteValue evaluated{};
                const int status = evaluate_value(
                    input[position],
                    scale_in,
                    scale_step,
                    bias,
                    value_left,
                    slope_left,
                    value_right,
                    slope_right,
                    lut_rows,
                    &evaluated
                );
                if (status != 0) {
                    statuses[worker] = status;
                    bad_indices[worker] = position;
                    return;
                }
                output[position] = evaluated.output;
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    std::uint64_t earliest = count;
    int earliest_status = 0;
    for (std::uint32_t worker = 0; worker < worker_count; ++worker) {
        if (statuses[worker] != 0 && bad_indices[worker] < earliest) {
            earliest = bad_indices[worker];
            earliest_status = statuses[worker];
        }
    }
    if (earliest_status != 0) {
        *bad_index = earliest;
        return earliest_status;
    }
    return 0;
}
