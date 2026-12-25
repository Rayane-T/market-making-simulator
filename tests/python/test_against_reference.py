"""Random requests must produce identical events from the C++ and reference books."""

import mms
import numpy as np
import pytest
from mms import Action, CancelReason, EventKind, OrderType, RejectReason, Side
from reference_book import ReferenceBook

BATCHES = 50
BATCH_SIZE = 100


def random_requests(rng, count):
    """Few IDs and prices, so that orders often collide, cross and reuse IDs."""
    requests = np.zeros(count, dtype=mms.REQUEST_DTYPE)
    requests["action"] = rng.choice(
        [Action.SUBMIT, Action.CANCEL, Action.MODIFY], count, p=[0.6, 0.15, 0.25]
    )
    requests["side"] = rng.integers(0, len(Side), count)
    requests["type"] = rng.choice(
        [
            OrderType.LIMIT,
            OrderType.MARKET,
            OrderType.IMMEDIATE_OR_CANCEL,
            OrderType.POST_ONLY,
        ],
        count,
        p=[0.6, 0.05, 0.1, 0.25],
    )
    requests["id"] = rng.integers(0, 100, count)
    requests["price"] = rng.integers(-6, 7, count)
    requests["quantity"] = rng.integers(1, 11, count)
    unusual = rng.random(count) < 0.03
    limit = mms.OrderBook.MAX_QUANTITY
    requests["quantity"][unusual] = rng.choice([-1, 0, limit, limit + 1], unusual.sum())
    return requests


def state(book):
    """Everything the C++ book shows about its resting orders."""
    return (
        len(book),
        book.best_bid(),
        book.best_ask(),
        [[book.quantity_at(side, price) for price in range(-7, 8)] for side in Side],
    )


def reference_state(book):
    bids = [order.price for order in book.orders if order.side == Side.BUY]
    asks = [order.price for order in book.orders if order.side == Side.SELL]
    return (
        len(book.orders),
        max(bids, default=None),
        min(asks, default=None),
        [
            [
                sum(o.quantity for o in book.orders if (o.side, o.price) == (side, price))
                for price in range(-7, 8)
            ]
            for side in Side
        ],
    )


@pytest.mark.parametrize("seed", range(20))
def test_random_requests_match_the_reference(seed):
    rng = np.random.default_rng(seed)
    book, reference = mms.OrderBook(), ReferenceBook()
    for batch in range(BATCHES):
        requests = random_requests(rng, BATCH_SIZE)
        actual, expected = book.process(requests).tolist(), reference.process(requests)
        for got, want in zip(actual, expected):
            assert got == want, f"batch {batch}, request {requests[want[0]]}"
        assert len(actual) == len(expected), f"batch {batch}"
        assert state(book) == reference_state(reference), f"batch {batch}"


def test_random_requests_reach_every_outcome():
    """Guards the test above: it proves little if the requests stop being varied."""
    events = mms.OrderBook().process(random_requests(np.random.default_rng(0), 5000))
    seen = set(events[["kind", "reason", "kept_priority"]].tolist())
    assert seen == {
        (EventKind.ACCEPTED, 0, False),
        (EventKind.TRADE, 0, False),
        (EventKind.MODIFIED, 0, False),
        (EventKind.MODIFIED, 0, True),
        *((EventKind.CANCELLED, reason, False) for reason in CancelReason),
        *((EventKind.REJECTED, reason, False) for reason in RejectReason),
    }
