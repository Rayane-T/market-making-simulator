#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

#include "mms/events.hpp"
#include "mms/types.hpp"

namespace mms {

enum class OrderType : std::uint8_t {
    Limit,
    Market,
    ImmediateOrCancel,
    PostOnly,
};

struct NewOrder {
    OrderId id;
    Side side;
    OrderType type;
    Price price;  // Ignored for market orders.
    Quantity quantity;
};

// The book for one instrument. Orders match by best price, then by arrival.
//
// Each request appends what happened to `events`, in order, and never clears it,
// so one vector can collect a whole batch.
class OrderBook {
  public:
    // Larger orders are rejected, which keeps the total at a price from overflowing.
    static constexpr Quantity kMaxQuantity = 1'000'000'000;

    OrderBook() = default;
    // The ID lookup points into the price levels, so a copy would point into the original.
    OrderBook(const OrderBook&) = delete;
    OrderBook& operator=(const OrderBook&) = delete;
    OrderBook(OrderBook&&) = default;
    OrderBook& operator=(OrderBook&&) = default;
    ~OrderBook() = default;

    // An ID must be unique among resting orders. It can be reused once its order is gone.
    void submit(const NewOrder& order, std::vector<Event>& events);

    void cancel(OrderId id, std::vector<Event>& events);

    // `quantity` is the new open quantity, not counting what has already traded.
    // The order keeps its place in the queue only if the price is unchanged and the
    // quantity does not grow. Otherwise it is treated as a new arrival, and may trade.
    void modify(OrderId id, Price price, Quantity quantity, std::vector<Event>& events);

    [[nodiscard]] std::optional<Price> best_bid() const;
    [[nodiscard]] std::optional<Price> best_ask() const;
    [[nodiscard]] Quantity quantity_at(Side side, Price price) const;
    [[nodiscard]] std::size_t order_count() const noexcept { return orders_by_id_.size(); }

  private:
    struct Order {
        OrderId id;
        Side side;
        bool post_only;
        Price price;
        Quantity quantity;
    };

    struct Level {
        std::list<Order> orders;  // Oldest first.
        Quantity quantity = 0;
    };

    using Levels = std::map<Price, Level>;  // Lowest price first, on both sides.

    [[nodiscard]] Levels& levels(Side side) noexcept { return side == Side::Buy ? bids_ : asks_; }
    [[nodiscard]] bool would_trade(Side side, Price price) const;

    // Trades `taker` until it is filled or no resting order is acceptable.
    void match(Order& taker, bool any_price, std::vector<Event>& events);
    void rest(const Order& order);
    void remove(std::list<Order>::iterator order);

    Levels bids_;
    Levels asks_;
    std::unordered_map<OrderId, std::list<Order>::iterator> orders_by_id_;
};

}  // namespace mms
