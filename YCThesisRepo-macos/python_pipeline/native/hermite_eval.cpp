#include <cmath>
#include <cstdint>
#include <limits>

namespace {

using i128 = __int128_t;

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
    const i128 step = static_cast<i128>(scale_step);
    const i128 step_squared = step * step;
    const i128 step_cubed = step_squared * step;
    const i128 step_fourth = step_cubed * step;
    const i128 domain_width =
        static_cast<i128>(lut_rows) * static_cast<i128>(scale_step);

    for (std::uint64_t position = 0; position < count; ++position) {
        const double value = static_cast<double>(input[position]);
        if (!std::isfinite(value)) {
            *bad_index = position;
            return 2;
        }
        const auto quantized = static_cast<std::int64_t>(
            std::nearbyint(value * static_cast<double>(scale_in))
        );
        const i128 shifted =
            static_cast<i128>(quantized) + static_cast<i128>(bias);
        if (shifted < 0 || shifted >= domain_width) {
            *bad_index = position;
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
            *bad_index = position;
            return 3;
        }

        const auto result = static_cast<std::int64_t>(quotient);
        output_int[position] = result;
        remainder_int[position] = static_cast<std::uint64_t>(remainder);
        output[position] = static_cast<float>(
            static_cast<double>(result) / static_cast<double>(scale_in)
        );
    }
    return 0;
}
