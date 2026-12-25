#include "mms/order_book.hpp"

#include <algorithm>
#include <iterator>

namespace mms {
namespace {

bool valid_quantity(Quantity quantity) {
    return quantity > 0 && quantity <= OrderBook::kMaxQuantity;
}

// Whether an order on `side` limited to `limit` can trade with one resting at `resting`.
bool acceptable(Side side, Price limit, Price resting) {
    return side == Side::Buy ? resting <= limit : resting >= limit;
}

}  // namespace

void OrderBook::submit(const NewOrder& order, std::vector<Event>& events) {
    if (!valid_quantity(order.quantity)) {
        events.push_back(Rejected{order.id, RejectReason::InvalidQuantity});
        return;
    }
    if (orders_by_id_.contains(order.id)) {
        events.push_back(Rejected{order.id, RejectReason::DuplicateId});
        return;
    }
    const bool post_only = order.type == OrderType::PostOnly;
    if (post_only && would_trade(order.side, order.price)) {
        events.push_back(Rejected{order.id, RejectReason::WouldTrade});
        return;
    }

    events.push_back(Accepted{order.id});
    Order taker{order.id, order.side, post_only, order.price, order.quantity};
    match(taker, order.type == OrderType::Market, events);
    if (taker.quantity == 0) {
        return;
    }
    if (order.type == OrderType::Market || order.type == OrderType::ImmediateOrCancel) {
        events.push_back(Cancelled{taker.id, taker.quantity, CancelReason::Unfilled});
    } else {
        rest(taker);
    }
}

void OrderBook::cancel(OrderId id, std::vector<Event>& events) {
    const auto found = orders_by_id_.find(id);
    if (found == orders_by_id_.end()) {
        events.push_back(Rejected{id, RejectReason::UnknownId});
        return;
    }
    events.push_back(Cancelled{id, found->second->quantity, CancelReason::Requested});
    remove(found->second);
}

void OrderBook::modify(OrderId id, Price price, Quantity quantity, std::vector<Event>& events) {
    const auto found = orders_by_id_.find(id);
    if (found == orders_by_id_.end()) {
        events.push_back(Rejected{id, RejectReason::UnknownId});
        return;
    }
    if (!valid_quantity(quantity)) {
        events.push_back(Rejected{id, RejectReason::InvalidQuantity});
        return;
    }

    const auto resting = found->second;
    if (price == resting->price && quantity <= resting->quantity) {
        levels(resting->side).at(price).quantity -= resting->quantity - quantity;
        resting->quantity = quantity;
        events.push_back(Modified{id, price, quantity, true});
        return;
    }
    if (resting->post_only && would_trade(resting->side, price)) {
        events.push_back(Rejected{id, RejectReason::WouldTrade});
        return;
    }

    Order moved = *resting;
    moved.price = price;
    moved.quantity = quantity;
    remove(resting);
    events.push_back(Modified{id, price, quantity, false});
    match(moved, false, events);
    if (moved.quantity > 0) {
        rest(moved);
    }
}

std::optional<Price> OrderBook::best_bid() const {
    return bids_.empty() ? std::nullopt : std::optional{bids_.rbegin()->first};
}

std::optional<Price> OrderBook::best_ask() const {
    return asks_.empty() ? std::nullopt : std::optional{asks_.begin()->first};
}

Quantity OrderBook::quantity_at(Side side, Price price) const {
    const Levels& levels = side == Side::Buy ? bids_ : asks_;
    const auto level = levels.find(price);
    return level == levels.end() ? 0 : level->second.quantity;
}

bool OrderBook::would_trade(Side side, Price price) const {
    const auto best = side == Side::Buy ? best_ask() : best_bid();
    return best && acceptable(side, price, *best);
}

void OrderBook::match(Order& taker, bool any_price, std::vector<Event>& events) {
    Levels& makers = levels(opposite(taker.side));
    while (taker.quantity > 0 && !makers.empty()) {
        const auto best = taker.side == Side::Buy ? makers.begin() : std::prev(makers.end());
        if (!any_price && !acceptable(taker.side, taker.price, best->first)) {
            return;
        }
        Level& level = best->second;
        while (taker.quantity > 0 && !level.orders.empty()) {
            Order& maker = level.orders.front();
            const Quantity traded = std::min(taker.quantity, maker.quantity);
            events.push_back(Trade{maker.id, taker.id, taker.side, maker.price, traded});
            taker.quantity -= traded;
            maker.quantity -= traded;
            level.quantity -= traded;
            if (maker.quantity == 0) {
                orders_by_id_.erase(maker.id);
                level.orders.pop_front();
            }
        }
        if (level.orders.empty()) {
            makers.erase(best);
        }
    }
}

void OrderBook::rest(const Order& order) {
    Level& level = levels(order.side)[order.price];
    level.orders.push_back(order);
    level.quantity += order.quantity;
    orders_by_id_.emplace(order.id, std::prev(level.orders.end()));
}

void OrderBook::remove(std::list<Order>::iterator order) {
    Levels& side = levels(order->side);
    const auto level = side.find(order->price);
    level->second.quantity -= order->quantity;
    orders_by_id_.erase(order->id);
    level->second.orders.erase(order);
    if (level->second.orders.empty()) {
        side.erase(level);
    }
}

}  // namespace mms
