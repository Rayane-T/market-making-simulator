#include <pybind11/native_enum.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "mms/order_book.hpp"

namespace py = pybind11;
using namespace mms;

namespace {

enum class Action : std::uint8_t { Submit, Cancel, Modify };

// In the order of the alternatives in Event.
enum class EventKind : std::uint8_t { Accepted, Trade, Cancelled, Modified, Rejected };

// One row of the array passed to `process`. The enums are raw bytes here because
// Python can write any value, so they are checked before use.
struct RequestRow {
    std::uint8_t action;
    std::uint8_t side;
    std::uint8_t type;
    OrderId id;
    Price price;
    Quantity quantity;
};

// One row of the array returned by `process`.
struct EventRow {
    std::int64_t request;
    std::uint8_t kind;
    std::uint8_t side;
    std::uint8_t reason;
    bool kept_priority;
    OrderId id;
    OrderId maker_id;
    Price price;
    Quantity quantity;
};

template <typename Enum>
constexpr std::uint8_t to_byte(Enum value) {
    return static_cast<std::uint8_t>(value);
}

RequestRow read_row(const py::array_t<RequestRow, 0>& requests, py::ssize_t i) {
    RequestRow row;
    // Copied because NumPy does not promise that rows are aligned.
    std::memcpy(&row, requests.data(i), sizeof row);
    return row;
}

void check_row(const RequestRow& row, py::ssize_t i) {
    const auto fail = [i](const char* field) {
        throw py::value_error("request " + std::to_string(i) + " has an invalid " + field);
    };
    if (row.action > to_byte(Action::Modify)) {
        fail("action");
    }
    if (row.action == to_byte(Action::Submit)) {
        if (row.side > to_byte(Side::Sell)) {
            fail("side");
        }
        if (row.type > to_byte(OrderType::PostOnly)) {
            fail("type");
        }
    }
}

void apply(OrderBook& book, const RequestRow& row, std::vector<Event>& events) {
    switch (static_cast<Action>(row.action)) {
        case Action::Submit:
            book.submit({row.id, static_cast<Side>(row.side), static_cast<OrderType>(row.type),
                         row.price, row.quantity},
                        events);
            return;
        case Action::Cancel:
            book.cancel(row.id, events);
            return;
        case Action::Modify:
            book.modify(row.id, row.price, row.quantity, events);
            return;
    }
}

EventRow to_row(const Event& event, py::ssize_t request) {
    EventRow row{};
    row.request = request;
    row.kind = static_cast<std::uint8_t>(event.index());
    std::visit(
        [&row](const auto& e) {
            using T = std::decay_t<decltype(e)>;
            if constexpr (std::is_same_v<T, Trade>) {
                row.id = e.taker_id;
                row.maker_id = e.maker_id;
                row.side = to_byte(e.taker_side);
                row.price = e.price;
                row.quantity = e.quantity;
            } else {
                row.id = e.id;
            }
            if constexpr (std::is_same_v<T, Cancelled>) {
                row.quantity = e.quantity;
                row.reason = to_byte(e.reason);
            }
            if constexpr (std::is_same_v<T, Modified>) {
                row.price = e.price;
                row.quantity = e.quantity;
                row.kept_priority = e.kept_priority;
            }
            if constexpr (std::is_same_v<T, Rejected>) {
                row.reason = to_byte(e.reason);
            }
        },
        event);
    return row;
}

py::array_t<EventRow> process(OrderBook& book, const py::array_t<RequestRow, 0>& requests) {
    if (requests.ndim() != 1) {
        throw py::value_error("requests must be a one-dimensional array");
    }
    const py::ssize_t count = requests.shape(0);
    // Check every row first, so a bad one leaves the book untouched.
    for (py::ssize_t i = 0; i < count; ++i) {
        check_row(read_row(requests, i), i);
    }

    std::vector<EventRow> rows;
    rows.reserve(static_cast<std::size_t>(count));
    std::vector<Event> events;
    for (py::ssize_t i = 0; i < count; ++i) {
        events.clear();
        apply(book, read_row(requests, i), events);
        for (const Event& event : events) {
            rows.push_back(to_row(event, i));
        }
    }
    return py::array_t<EventRow>(static_cast<py::ssize_t>(rows.size()), rows.data());
}

// Shows an event as its name and fields, such as "Accepted(id=1)".
template <typename T, typename... Fields>
void bind_event(py::module_& m, const char* name, const char* doc,
                std::pair<const char*, Fields T::*>... fields) {
    py::class_<T> cls(m, name, doc);
    (cls.def_readonly(fields.first, fields.second), ...);
    cls.def("__eq__", [](const T& a, const T& b) { return a == b; }, py::is_operator());
    cls.def("__repr__", [name, fields...](const T& event) {
        std::string out = std::string(name) + "(";
        const char* separator = "";
        ((out += separator + std::string(fields.first) + "=" +
                 std::string(py::repr(py::cast(event.*(fields.second)))),
          separator = ", "),
         ...);
        return out + ")";
    });
}

template <typename Request>
std::vector<Event> collect(Request request) {
    std::vector<Event> events;
    request(events);
    return events;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ matching engine";

    py::native_enum<Side>(m, "Side", "enum.IntEnum")
        .value("BUY", Side::Buy)
        .value("SELL", Side::Sell)
        .finalize();
    py::native_enum<OrderType>(m, "OrderType", "enum.IntEnum")
        .value("LIMIT", OrderType::Limit)
        .value("MARKET", OrderType::Market)
        .value("IMMEDIATE_OR_CANCEL", OrderType::ImmediateOrCancel)
        .value("POST_ONLY", OrderType::PostOnly)
        .finalize();
    py::native_enum<CancelReason>(m, "CancelReason", "enum.IntEnum")
        .value("REQUESTED", CancelReason::Requested)
        .value("UNFILLED", CancelReason::Unfilled)
        .finalize();
    py::native_enum<RejectReason>(m, "RejectReason", "enum.IntEnum")
        .value("INVALID_QUANTITY", RejectReason::InvalidQuantity)
        .value("DUPLICATE_ID", RejectReason::DuplicateId)
        .value("UNKNOWN_ID", RejectReason::UnknownId)
        .value("WOULD_TRADE", RejectReason::WouldTrade)
        .finalize();
    py::native_enum<Action>(m, "Action", "enum.IntEnum")
        .value("SUBMIT", Action::Submit)
        .value("CANCEL", Action::Cancel)
        .value("MODIFY", Action::Modify)
        .finalize();
    py::native_enum<EventKind>(m, "EventKind", "enum.IntEnum")
        .value("ACCEPTED", EventKind::Accepted)
        .value("TRADE", EventKind::Trade)
        .value("CANCELLED", EventKind::Cancelled)
        .value("MODIFIED", EventKind::Modified)
        .value("REJECTED", EventKind::Rejected)
        .finalize();

    bind_event<Accepted>(m, "Accepted", "The order passed validation.",
                         std::pair{"id", &Accepted::id});
    bind_event<Trade>(m, "Trade", "An arriving order matched a resting one, at its price.",
                      std::pair{"maker_id", &Trade::maker_id},
                      std::pair{"taker_id", &Trade::taker_id},
                      std::pair{"taker_side", &Trade::taker_side},
                      std::pair{"price", &Trade::price}, std::pair{"quantity", &Trade::quantity});
    bind_event<Cancelled>(
        m, "Cancelled", "The order's open quantity left the book.", std::pair{"id", &Cancelled::id},
        std::pair{"quantity", &Cancelled::quantity}, std::pair{"reason", &Cancelled::reason});
    bind_event<Modified>(m, "Modified", "The order has a new price or quantity.",
                         std::pair{"id", &Modified::id}, std::pair{"price", &Modified::price},
                         std::pair{"quantity", &Modified::quantity},
                         std::pair{"kept_priority", &Modified::kept_priority});
    bind_event<Rejected>(m, "Rejected", "The request changed nothing.",
                         std::pair{"id", &Rejected::id}, std::pair{"reason", &Rejected::reason});

    PYBIND11_NUMPY_DTYPE(RequestRow, action, side, type, id, price, quantity);
    PYBIND11_NUMPY_DTYPE(EventRow, request, kind, side, reason, kept_priority, id, maker_id, price,
                         quantity);
    m.attr("REQUEST_DTYPE") = py::dtype::of<RequestRow>();
    m.attr("EVENT_DTYPE") = py::dtype::of<EventRow>();

    py::class_<OrderBook>(m, "OrderBook",
                          "The book for one instrument. Prices are whole numbers of ticks.")
        .def(py::init<>())
        .def_readonly_static("MAX_QUANTITY", &OrderBook::kMaxQuantity)
        .def(
            "submit",
            [](OrderBook& book, OrderId id, Side side, OrderType type, Price price,
               Quantity quantity) {
                return collect([&](std::vector<Event>& events) {
                    book.submit({id, side, type, price, quantity}, events);
                });
            },
            py::arg("id"), py::arg("side"), py::arg("type"), py::arg("price"), py::arg("quantity"),
            "Submit an order and return its events. The price of a market order is ignored.")
        .def(
            "cancel",
            [](OrderBook& book, OrderId id) {
                return collect([&](std::vector<Event>& events) { book.cancel(id, events); });
            },
            py::arg("id"), "Cancel a resting order and return its events.")
        .def(
            "modify",
            [](OrderBook& book, OrderId id, Price price, Quantity quantity) {
                return collect(
                    [&](std::vector<Event>& events) { book.modify(id, price, quantity, events); });
            },
            py::arg("id"), py::arg("price"), py::arg("quantity"),
            "Set a resting order's price and open quantity, and return its events.\n\n"
            "It keeps its place in the queue only if the price is unchanged and the\n"
            "quantity does not grow.")
        .def("process", &process, py::arg("requests").noconvert(),
             "Apply an array of requests in order and return an array of events.\n\n"
             "`requests` has dtype REQUEST_DTYPE. Cancels use only `id`, and modifies use\n"
             "only `id`, `price` and `quantity`. An invalid action, side or type raises\n"
             "ValueError before any request is applied.\n\n"
             "The result has dtype EVENT_DTYPE. `request` is the index of the request that\n"
             "caused the event. For a trade, `id` and `side` are the taker's. `reason` is a\n"
             "CancelReason or a RejectReason, depending on `kind`. Fields that do not apply\n"
             "to an event are zero.")
        .def("best_bid", &OrderBook::best_bid, "The highest buy price, or None.")
        .def("best_ask", &OrderBook::best_ask, "The lowest sell price, or None.")
        .def("quantity_at", &OrderBook::quantity_at, py::arg("side"), py::arg("price"),
             "The total open quantity at a price.")
        .def("__len__", &OrderBook::order_count, "The number of resting orders.")
        // An empty book is still a book, so it should not be falsy.
        .def("__bool__", [](const OrderBook&) { return true; });
}
