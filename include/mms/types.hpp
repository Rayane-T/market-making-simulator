#pragma once

#include <cstdint>

namespace mms {

// A price is a whole number of ticks, never a float, so comparisons are exact.
using Price = std::int64_t;
using Quantity = std::int64_t;
using OrderId = std::uint64_t;

enum class Side : std::uint8_t { Buy, Sell };

[[nodiscard]] constexpr Side opposite(Side side) noexcept {
    return side == Side::Buy ? Side::Sell : Side::Buy;
}

}  // namespace mms
