// Measures the matching engine's throughput and latency on a synthetic workload.
//
// Usage: mms_benchmark [requests]
//
// The workload is generated before anything is timed, and is the same on every run.
// Prices spread around a mid price that drifts at random. The mix of requests keeps
// the number of resting orders near a target, so each table is for one book size.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <variant>
#include <vector>

#include "mms/order_book.hpp"

using namespace mms;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kRepeats = 5;

enum class Kind : std::uint8_t { Rest, Take, Cancel, Modify };
constexpr std::array<std::string_view, 4> kKindNames{"rest", "take", "cancel", "modify"};

struct Request {
    Kind kind;
    NewOrder order;  // Cancels use only the ID. Modifies use the ID, price and quantity.
};

struct Workload {
    std::vector<Request> fill;  // Builds the starting book. Not timed.
    std::vector<Request> timed;
};

void apply(OrderBook& book, const Request& request, std::vector<Event>& events) {
    const NewOrder& order = request.order;
    switch (request.kind) {
        case Kind::Rest:
        case Kind::Take:
            book.submit(order, events);
            return;
        case Kind::Cancel:
            book.cancel(order.id, events);
            return;
        case Kind::Modify:
            book.modify(order.id, order.price, order.quantity, events);
            return;
    }
}

// Plays the requests into a book of its own as it goes, so that cancels and modifies
// always name an order that is still resting.
class Generator {
  public:
    Workload generate(std::size_t resting, std::size_t count) {
        Workload workload;
        while (live_.size() < resting) {
            workload.fill.push_back(play(rest()));
        }
        workload.timed.reserve(count);
        while (workload.timed.size() < count) {
            workload.timed.push_back(play(next(resting)));
        }
        return workload;
    }

  private:
    struct Tracked {
        Side side;
        Price price;
        Quantity open;
        std::size_t position;  // In live_.
    };

    // Standard distributions differ between libraries, which would change the workload.
    std::uint64_t below(std::uint64_t bound) { return random_() % bound; }

    Request next(std::size_t resting) {
        if (below(100) == 0) {
            mid_ += below(2) == 0 ? 1 : -1;
        }
        const std::uint64_t roll = below(100);
        if (roll < 5) {
            return {Kind::Take, {++last_id_, side(), OrderType::Market, 0, quantity() * 3}};
        }
        if (roll < 15 && !live_.empty()) {
            return modify();
        }
        return live_.size() < resting ? rest() : cancel();
    }

    Request rest() {
        const Side s = side();
        return {Kind::Rest, {++last_id_, s, OrderType::PostOnly, passive_price(s), quantity()}};
    }

    Request cancel() { return {Kind::Cancel, {pick(), Side::Buy, OrderType::Limit, 0, 0}}; }

    Request modify() {
        const OrderId id = pick();
        const Tracked& order = orders_[id];
        // Half shrink in place, and half move to a new price.
        if (below(2) == 0) {
            const Quantity smaller = std::max<Quantity>(1, order.open / 2);
            return {Kind::Modify, {id, order.side, OrderType::PostOnly, order.price, smaller}};
        }
        return {Kind::Modify,
                {id, order.side, OrderType::PostOnly, passive_price(order.side), quantity()}};
    }

    Side side() { return below(2) == 0 ? Side::Buy : Side::Sell; }
    Quantity quantity() { return static_cast<Quantity>(1 + below(100)); }
    OrderId pick() { return live_[below(live_.size())]; }

    // Between 1 and 100 ticks from the mid, and more often close to it. Kept clear of the
    // other side, where older orders may still rest, so that no post-only order is rejected.
    Price passive_price(Side s) {
        const auto distance = static_cast<Price>(1 + std::min(below(100), below(100)));
        if (s == Side::Buy) {
            return std::min(mid_ - distance, book_.best_ask().value_or(mid_) - 1);
        }
        return std::max(mid_ + distance, book_.best_bid().value_or(mid_) + 1);
    }

    Request play(Request request) {
        events_.clear();
        apply(book_, request, events_);
        orders_.resize(last_id_ + 1);
        for (const Event& event : events_) {
            if (const auto* trade = std::get_if<Trade>(&event)) {
                Tracked& maker = orders_[trade->maker_id];
                maker.open -= trade->quantity;
                if (maker.open == 0) {
                    forget(trade->maker_id);
                }
            } else if (const auto* cancelled = std::get_if<Cancelled>(&event)) {
                if (cancelled->reason == CancelReason::Requested) {
                    forget(cancelled->id);
                }
            } else if (const auto* modified = std::get_if<Modified>(&event)) {
                orders_[modified->id].price = modified->price;
                orders_[modified->id].open = modified->quantity;
            } else if (std::holds_alternative<Accepted>(event) && request.kind == Kind::Rest) {
                const NewOrder& order = request.order;
                orders_[order.id] = {order.side, order.price, order.quantity, live_.size()};
                live_.push_back(order.id);
            }
        }
        return request;
    }

    void forget(OrderId id) {
        const std::size_t position = orders_[id].position;
        live_[position] = live_.back();
        orders_[live_[position]].position = position;
        live_.pop_back();
    }

    std::mt19937_64 random_{1};
    Price mid_ = 10'000;
    OrderId last_id_ = 0;
    OrderBook book_;
    std::vector<Event> events_;
    std::vector<Tracked> orders_;  // By ID.
    std::vector<OrderId> live_;
};

void fill(OrderBook& book, const Workload& workload, std::vector<Event>& events) {
    for (const Request& request : workload.fill) {
        events.clear();
        apply(book, request, events);
    }
}

double nanoseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::nano>(duration).count();
}

double median(std::vector<double> values) {
    std::ranges::sort(values);
    return values[values.size() / 2];
}

// Timed as a whole, so reading the clock costs nothing per request.
double requests_per_second(const Workload& workload) {
    std::vector<double> rates;
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
        OrderBook book;
        std::vector<Event> events;
        fill(book, workload, events);
        const auto start = Clock::now();
        for (const Request& request : workload.timed) {
            events.clear();
            apply(book, request, events);
        }
        const double elapsed = nanoseconds(Clock::now() - start);
        rates.push_back(static_cast<double>(workload.timed.size()) * 1e9 / elapsed);
    }
    return median(rates);
}

void print_latency(std::string_view name, std::vector<double>& samples) {
    if (samples.empty()) {
        return;
    }
    std::ranges::sort(samples);
    const auto percentile = [&samples](double p) {
        return samples[static_cast<std::size_t>(p * static_cast<double>(samples.size() - 1))];
    };
    std::printf("  %-8.*s %10zu %8.0f %8.0f %8.0f %8.0f %10.0f\n", static_cast<int>(name.size()),
                name.data(), samples.size(), percentile(0.5), percentile(0.9), percentile(0.99),
                percentile(0.999), samples.back());
}

void report_latency(const Workload& workload) {
    std::vector<double> all;
    std::array<std::vector<double>, kKindNames.size()> by_kind;
    all.reserve(workload.timed.size() * kRepeats);
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
        OrderBook book;
        std::vector<Event> events;
        fill(book, workload, events);
        for (const Request& request : workload.timed) {
            events.clear();
            const auto start = Clock::now();
            apply(book, request, events);
            const double elapsed = nanoseconds(Clock::now() - start);
            all.push_back(elapsed);
            by_kind[static_cast<std::size_t>(request.kind)].push_back(elapsed);
        }
    }
    std::printf("  %-8s %10s %8s %8s %8s %8s %10s\n", "ns", "samples", "p50", "p90", "p99", "p99.9",
                "max");
    print_latency("all", all);
    for (std::size_t kind = 0; kind < by_kind.size(); ++kind) {
        print_latency(kKindNames[kind], by_kind[kind]);
    }
}

double clock_cost() {
    std::vector<double> samples(100'000);
    for (double& sample : samples) {
        const auto start = Clock::now();
        sample = nanoseconds(Clock::now() - start);
    }
    return median(samples);
}

}  // namespace

int main(int argc, char** argv) {
    const long long count = argc > 1 ? std::atoll(argv[1]) : 1'000'000;
    if (argc > 2 || count <= 0) {
        std::fprintf(stderr, "usage: %s [requests]\n", argv[0]);
        return 1;
    }
#ifndef NDEBUG
    std::puts("Warning: this is not a release build, so the numbers mean little.");
#endif
    std::printf("Latencies include about %.0f ns for reading the clock.\n", clock_cost());
    for (const std::size_t resting :
         {std::size_t{1'000}, std::size_t{10'000}, std::size_t{100'000}}) {
        const Workload workload = Generator{}.generate(resting, static_cast<std::size_t>(count));
        std::printf("\n%zu resting orders: %.2f million requests per second\n", resting,
                    requests_per_second(workload) / 1e6);
        report_latency(workload);
    }
}
