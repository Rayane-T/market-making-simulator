#include "mms/order_book.hpp"

#include <catch2/catch_test_macros.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

using namespace mms;

// Lets a failed check print the events instead of "{?}".
template <>
struct Catch::StringMaker<Event> {
    static std::string convert(const Event& event) {
        std::ostringstream out;
        std::visit(
            [&out](const auto& e) {
                using T = std::decay_t<decltype(e)>;
                if constexpr (std::is_same_v<T, Accepted>) {
                    out << "Accepted " << e.id;
                } else if constexpr (std::is_same_v<T, Trade>) {
                    out << "Trade maker " << e.maker_id << " taker " << e.taker_id << ' '
                        << (e.taker_side == Side::Buy ? "buy " : "sell ") << e.quantity << " @ "
                        << e.price;
                } else if constexpr (std::is_same_v<T, Cancelled>) {
                    out << "Cancelled " << e.id << " quantity " << e.quantity << " reason "
                        << static_cast<int>(e.reason);
                } else if constexpr (std::is_same_v<T, Modified>) {
                    out << "Modified " << e.id << " to " << e.quantity << " @ " << e.price
                        << (e.kept_priority ? " kept" : " lost") << " priority";
                } else {
                    out << "Rejected " << e.id << " reason " << static_cast<int>(e.reason);
                }
            },
            event);
        return out.str();
    }
};

namespace {

using Events = std::vector<Event>;
constexpr auto Buy = Side::Buy;
constexpr auto Sell = Side::Sell;

// Returns the events of each request on its own.
struct Book {
    OrderBook book;

    Events submit(OrderId id, Side side, OrderType type, Price price, Quantity quantity) {
        Events events;
        book.submit({id, side, type, price, quantity}, events);
        return events;
    }
    Events limit(OrderId id, Side side, Price price, Quantity quantity) {
        return submit(id, side, OrderType::Limit, price, quantity);
    }
    Events market(OrderId id, Side side, Quantity quantity) {
        return submit(id, side, OrderType::Market, 0, quantity);
    }
    Events cancel(OrderId id) {
        Events events;
        book.cancel(id, events);
        return events;
    }
    Events modify(OrderId id, Price price, Quantity quantity) {
        Events events;
        book.modify(id, price, quantity, events);
        return events;
    }
};

}  // namespace

TEST_CASE("a new book is empty") {
    const OrderBook book;
    CHECK(book.best_bid() == std::nullopt);
    CHECK(book.best_ask() == std::nullopt);
    CHECK(book.quantity_at(Buy, 100) == 0);
    CHECK(book.order_count() == 0);
}

TEST_CASE("limit orders that do not cross rest in the book") {
    Book b;
    CHECK(b.limit(1, Buy, 99, 10) == Events{Accepted{1}});
    CHECK(b.limit(2, Buy, 98, 5) == Events{Accepted{2}});
    CHECK(b.limit(3, Buy, 99, 7) == Events{Accepted{3}});
    CHECK(b.limit(4, Sell, 101, 4) == Events{Accepted{4}});
    CHECK(b.limit(5, Sell, 102, 6) == Events{Accepted{5}});

    CHECK(b.book.best_bid() == 99);
    CHECK(b.book.best_ask() == 101);
    CHECK(b.book.quantity_at(Buy, 99) == 17);
    CHECK(b.book.quantity_at(Sell, 99) == 0);
    CHECK(b.book.order_count() == 5);
}

TEST_CASE("the best price trades first, at the resting price") {
    Book b;
    SECTION("buying takes the lowest ask") {
        b.limit(1, Sell, 102, 5);
        b.limit(2, Sell, 101, 5);
        CHECK(b.limit(3, Buy, 103, 8) ==
              Events{Accepted{3}, Trade{2, 3, Buy, 101, 5}, Trade{1, 3, Buy, 102, 3}});
        CHECK(b.book.best_ask() == 102);
        CHECK(b.book.quantity_at(Sell, 102) == 2);
        CHECK(b.book.best_bid() == std::nullopt);
    }
    SECTION("selling takes the highest bid") {
        b.limit(1, Buy, 98, 5);
        b.limit(2, Buy, 99, 5);
        CHECK(b.limit(3, Sell, 97, 8) ==
              Events{Accepted{3}, Trade{2, 3, Sell, 99, 5}, Trade{1, 3, Sell, 98, 3}});
        CHECK(b.book.best_bid() == 98);
        CHECK(b.book.quantity_at(Buy, 98) == 2);
        CHECK(b.book.best_ask() == std::nullopt);
    }
}

TEST_CASE("the earliest order at a price trades first") {
    Book b;
    b.limit(9, Sell, 100, 5);
    b.limit(1, Sell, 100, 5);
    CHECK(b.limit(2, Buy, 100, 3) == Events{Accepted{2}, Trade{9, 2, Buy, 100, 3}});
    // A partly filled order stays at the front.
    CHECK(b.limit(3, Buy, 100, 4) ==
          Events{Accepted{3}, Trade{9, 3, Buy, 100, 2}, Trade{1, 3, Buy, 100, 2}});
    CHECK(b.book.quantity_at(Sell, 100) == 3);
}

TEST_CASE("what is left of a limit order rests at its own price") {
    Book b;
    b.limit(1, Sell, 100, 5);
    b.limit(2, Sell, 102, 5);
    CHECK(b.limit(3, Buy, 101, 8) == Events{Accepted{3}, Trade{1, 3, Buy, 100, 5}});
    CHECK(b.book.best_bid() == 101);
    CHECK(b.book.best_ask() == 102);
    CHECK(b.book.quantity_at(Buy, 101) == 3);
}

TEST_CASE("market orders take any price and never rest") {
    Book b;
    b.limit(1, Sell, 100, 5);
    b.limit(2, Sell, 5000, 5);
    CHECK(b.market(3, Buy, 12) == Events{Accepted{3}, Trade{1, 3, Buy, 100, 5},
                                         Trade{2, 3, Buy, 5000, 5},
                                         Cancelled{3, 2, CancelReason::Unfilled}});
    CHECK(b.market(4, Sell, 1) == Events{Accepted{4}, Cancelled{4, 1, CancelReason::Unfilled}});
    CHECK(b.book.order_count() == 0);

    // The price of a market sell is ignored too.
    b.limit(5, Buy, -3, 1);
    CHECK(b.market(6, Sell, 1) == Events{Accepted{6}, Trade{5, 6, Sell, -3, 1}});
}

TEST_CASE("immediate-or-cancel orders respect their price and never rest") {
    Book b;
    b.limit(1, Sell, 100, 5);
    b.limit(2, Sell, 101, 5);
    CHECK(b.submit(3, Buy, OrderType::ImmediateOrCancel, 100, 8) ==
          Events{Accepted{3}, Trade{1, 3, Buy, 100, 5}, Cancelled{3, 3, CancelReason::Unfilled}});
    CHECK(b.submit(4, Buy, OrderType::ImmediateOrCancel, 101, 5) ==
          Events{Accepted{4}, Trade{2, 4, Buy, 101, 5}});
    CHECK(b.book.order_count() == 0);
}

TEST_CASE("post-only orders rest or are rejected, but never take") {
    Book b;
    b.limit(1, Sell, 100, 5);
    CHECK(b.submit(2, Buy, OrderType::PostOnly, 100, 5) ==
          Events{Rejected{2, RejectReason::WouldTrade}});
    CHECK(b.submit(2, Buy, OrderType::PostOnly, 99, 5) == Events{Accepted{2}});
    CHECK(b.submit(3, Sell, OrderType::PostOnly, 99, 5) ==
          Events{Rejected{3, RejectReason::WouldTrade}});
    CHECK(b.book.best_bid() == 99);
    CHECK(b.book.quantity_at(Sell, 100) == 5);
}

TEST_CASE("cancel removes only the named order") {
    Book b;
    b.limit(1, Buy, 100, 5);
    b.limit(2, Buy, 100, 6);
    b.limit(3, Buy, 100, 7);
    b.market(4, Sell, 1);
    CHECK(b.cancel(2) == Events{Cancelled{2, 6, CancelReason::Requested}});
    CHECK(b.cancel(1) == Events{Cancelled{1, 4, CancelReason::Requested}});
    CHECK(b.book.quantity_at(Buy, 100) == 7);
    CHECK(b.cancel(3) == Events{Cancelled{3, 7, CancelReason::Requested}});
    CHECK(b.book.best_bid() == std::nullopt);
    CHECK(b.cancel(3) == Events{Rejected{3, RejectReason::UnknownId}});
}

TEST_CASE("modify keeps queue priority only when the order does not grow or move") {
    Book b;
    b.limit(1, Sell, 100, 5);
    b.limit(2, Sell, 100, 5);

    SECTION("a smaller quantity keeps priority") {
        CHECK(b.modify(1, 100, 2) == Events{Modified{1, 100, 2, true}});
        CHECK(b.book.quantity_at(Sell, 100) == 7);
        CHECK(b.market(3, Buy, 3) ==
              Events{Accepted{3}, Trade{1, 3, Buy, 100, 2}, Trade{2, 3, Buy, 100, 1}});
    }
    SECTION("an unchanged order keeps priority") {
        CHECK(b.modify(1, 100, 5) == Events{Modified{1, 100, 5, true}});
        CHECK(b.market(3, Buy, 1) == Events{Accepted{3}, Trade{1, 3, Buy, 100, 1}});
    }
    SECTION("a larger quantity loses priority") {
        CHECK(b.modify(1, 100, 6) == Events{Modified{1, 100, 6, false}});
        CHECK(b.book.quantity_at(Sell, 100) == 11);
        CHECK(b.market(3, Buy, 6) ==
              Events{Accepted{3}, Trade{2, 3, Buy, 100, 5}, Trade{1, 3, Buy, 100, 1}});
    }
    SECTION("a price change loses priority, even after moving back") {
        CHECK(b.modify(1, 101, 5) == Events{Modified{1, 101, 5, false}});
        CHECK(b.book.quantity_at(Sell, 100) == 5);
        CHECK(b.modify(1, 100, 5) == Events{Modified{1, 100, 5, false}});
        CHECK(b.market(3, Buy, 1) == Events{Accepted{3}, Trade{2, 3, Buy, 100, 1}});
    }
}

TEST_CASE("modify sets the open quantity, whatever has already traded") {
    Book b;
    b.limit(1, Sell, 100, 10);
    b.market(2, Buy, 4);
    CHECK(b.modify(1, 100, 5) == Events{Modified{1, 100, 5, true}});
    CHECK(b.book.quantity_at(Sell, 100) == 5);
}

TEST_CASE("an order modified to a crossing price trades") {
    Book b;
    b.limit(1, Sell, 101, 3);
    b.limit(2, Buy, 99, 5);
    CHECK(b.modify(2, 102, 5) == Events{Modified{2, 102, 5, false}, Trade{1, 2, Buy, 101, 3}});
    CHECK(b.book.best_bid() == 102);
    CHECK(b.book.quantity_at(Buy, 102) == 2);
    CHECK(b.limit(3, Sell, 102, 2) == Events{Accepted{3}, Trade{2, 3, Sell, 102, 2}});
    CHECK(b.book.order_count() == 0);
}

TEST_CASE("a rejected modify leaves the order as it was") {
    Book b;
    b.limit(1, Sell, 101, 3);
    b.submit(2, Buy, OrderType::PostOnly, 99, 5);
    CHECK(b.modify(2, 101, 5) == Events{Rejected{2, RejectReason::WouldTrade}});
    CHECK(b.modify(2, 98, 0) == Events{Rejected{2, RejectReason::InvalidQuantity}});
    CHECK(b.modify(7, 98, 1) == Events{Rejected{7, RejectReason::UnknownId}});
    CHECK(b.book.quantity_at(Buy, 99) == 5);
    // Still post-only after a move that was allowed.
    CHECK(b.modify(2, 100, 5) == Events{Modified{2, 100, 5, false}});
    CHECK(b.modify(2, 101, 5) == Events{Rejected{2, RejectReason::WouldTrade}});
}

TEST_CASE("invalid quantities are rejected") {
    Book b;
    for (const Quantity quantity : {Quantity{0}, Quantity{-1}, OrderBook::kMaxQuantity + 1}) {
        CHECK(b.limit(1, Buy, 100, quantity) == Events{Rejected{1, RejectReason::InvalidQuantity}});
    }
    CHECK(b.limit(1, Buy, 100, OrderBook::kMaxQuantity) == Events{Accepted{1}});
}

TEST_CASE("an ID can be reused only once its order is gone") {
    Book b;
    b.limit(1, Buy, 100, 5);
    CHECK(b.limit(1, Sell, 100, 5) == Events{Rejected{1, RejectReason::DuplicateId}});
    b.market(2, Sell, 5);
    CHECK(b.limit(1, Buy, 100, 5) == Events{Accepted{1}});
}

TEST_CASE("events are appended, not replaced") {
    OrderBook book;
    Events events;
    book.submit({1, Buy, OrderType::Limit, 100, 5}, events);
    book.cancel(1, events);
    CHECK(events == Events{Accepted{1}, Cancelled{1, 5, CancelReason::Requested}});
}

TEST_CASE("a moved book keeps working") {
    Book b;
    b.limit(1, Buy, 100, 5);
    b.limit(2, Buy, 100, 5);
    OrderBook moved = std::move(b.book);
    Events events;
    moved.cancel(1, events);
    moved.submit({3, Sell, OrderType::Market, 0, 5}, events);
    CHECK(events ==
          Events{Cancelled{1, 5, CancelReason::Requested}, Accepted{3}, Trade{2, 3, Sell, 100, 5}});
    CHECK(moved.order_count() == 0);
}
