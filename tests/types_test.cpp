#include "mms/types.hpp"

#include <catch2/catch_test_macros.hpp>
#include <type_traits>

TEST_CASE("each side is the opposite of the other") {
    CHECK(mms::opposite(mms::Side::Buy) == mms::Side::Sell);
    CHECK(mms::opposite(mms::Side::Sell) == mms::Side::Buy);
}

TEST_CASE("prices are whole ticks") {
    STATIC_CHECK(std::is_integral_v<mms::Price>);
    // Spreads and price differences can be negative.
    STATIC_CHECK(std::is_signed_v<mms::Price>);
}
