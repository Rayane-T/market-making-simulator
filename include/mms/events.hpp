#pragma once

#include <cstdint>
#include <variant>

#include "mms/types.hpp"

namespace mms {

// The order passed validation. Any trades it causes follow this event.
struct Accepted {
    OrderId id;
    bool operator==(const Accepted&) const = default;
};

// The maker was resting in the book, and the taker arrived and matched it.
// The price is always the maker's.
struct Trade {
    OrderId maker_id;
    OrderId taker_id;
    Side taker_side;
    Price price;
    Quantity quantity;
    bool operator==(const Trade&) const = default;
};

enum class CancelReason : std::uint8_t {
    Requested,
    // What was left of a market or immediate-or-cancel order after matching.
    Unfilled,
};

struct Cancelled {
    OrderId id;
    Quantity quantity;
    CancelReason reason;
    bool operator==(const Cancelled&) const = default;
};

// Any trades caused by the new price follow this event.
struct Modified {
    OrderId id;
    Price price;
    Quantity quantity;
    bool kept_priority;
    bool operator==(const Modified&) const = default;
};

enum class RejectReason : std::uint8_t {
    InvalidQuantity,
    DuplicateId,
    UnknownId,
    // A post-only order would have traded on arrival.
    WouldTrade,
};

// The request changed nothing in the book.
struct Rejected {
    OrderId id;
    RejectReason reason;
    bool operator==(const Rejected&) const = default;
};

using Event = std::variant<Accepted, Trade, Cancelled, Modified, Rejected>;

}  // namespace mms
