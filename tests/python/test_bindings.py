import mms
import numpy as np
import pytest
from mms import Action, CancelReason, EventKind, OrderType, RejectReason, Side


def requests(*rows):
    """Rows are (action, side, type, id, price, quantity)."""
    return np.array(list(rows), dtype=mms.REQUEST_DTYPE)


def test_submit_returns_typed_events():
    book = mms.OrderBook()
    [accepted] = book.submit(1, Side.SELL, OrderType.LIMIT, price=100, quantity=5)
    assert isinstance(accepted, mms.Accepted)
    assert accepted.id == 1

    accepted, trade, cancelled = book.submit(
        2, Side.BUY, OrderType.MARKET, price=0, quantity=8
    )
    assert isinstance(trade, mms.Trade)
    assert (trade.maker_id, trade.taker_id, trade.taker_side) == (1, 2, Side.BUY)
    assert (trade.price, trade.quantity) == (100, 5)
    assert isinstance(cancelled, mms.Cancelled)
    assert (cancelled.id, cancelled.quantity) == (2, 3)
    assert cancelled.reason is CancelReason.UNFILLED


def test_modify_and_cancel():
    book = mms.OrderBook()
    book.submit(1, Side.BUY, OrderType.LIMIT, 99, 5)
    [modified] = book.modify(1, price=99, quantity=3)
    assert isinstance(modified, mms.Modified)
    assert (modified.id, modified.price, modified.quantity) == (1, 99, 3)
    assert modified.kept_priority is True

    [cancelled] = book.cancel(1)
    assert cancelled.reason is CancelReason.REQUESTED
    [rejected] = book.cancel(1)
    assert isinstance(rejected, mms.Rejected)
    assert rejected.reason is RejectReason.UNKNOWN_ID


def test_book_state():
    book = mms.OrderBook()
    assert (book.best_bid(), book.best_ask(), len(book)) == (None, None, 0)
    assert book
    book.submit(1, Side.BUY, OrderType.LIMIT, 99, 5)
    book.submit(2, Side.SELL, OrderType.POST_ONLY, 101, 7)
    assert (book.best_bid(), book.best_ask(), len(book)) == (99, 101, 2)
    assert book.quantity_at(Side.SELL, 101) == 7


def test_events_compare_and_print():
    first, second = mms.OrderBook(), mms.OrderBook()
    for book in (first, second):
        book.submit(1, Side.SELL, OrderType.LIMIT, 100, 5)
    a = first.submit(2, Side.BUY, OrderType.LIMIT, 100, 5)
    b = second.submit(2, Side.BUY, OrderType.LIMIT, 100, 5)
    assert a == b
    assert a[0] != a[1]
    assert repr(a[1]) == (
        "Trade(maker_id=1, taker_id=2, taker_side=<Side.BUY: 0>, price=100, quantity=5)"
    )


@pytest.mark.parametrize("price", [100.0, 100.5, "100", None])
def test_prices_must_be_whole_ticks(price):
    with pytest.raises(TypeError):
        mms.OrderBook().submit(1, Side.BUY, OrderType.LIMIT, price, 5)


def test_process_reports_every_kind_of_event():
    book = mms.OrderBook()
    limit, market = OrderType.LIMIT, OrderType.MARKET
    events = book.process(
        requests(
            (Action.SUBMIT, Side.BUY, limit, 1, 100, 5),
            (Action.SUBMIT, Side.BUY, limit, 2, 99, 5),
            (Action.MODIFY, 0, 0, 2, 99, 4),
            (Action.SUBMIT, Side.SELL, market, 3, 0, 6),
            (Action.CANCEL, 0, 0, 2, 0, 0),
            (Action.CANCEL, 0, 0, 2, 0, 0),
        )
    )
    assert events.dtype == mms.EVENT_DTYPE
    kind = EventKind
    columns = ["request", "kind", "id", "maker_id", "side", "price", "quantity", "reason"]
    assert events[columns].tolist() == [
        (0, kind.ACCEPTED, 1, 0, 0, 0, 0, 0),
        (1, kind.ACCEPTED, 2, 0, 0, 0, 0, 0),
        (2, kind.MODIFIED, 2, 0, 0, 99, 4, 0),
        (3, kind.ACCEPTED, 3, 0, 0, 0, 0, 0),
        (3, kind.TRADE, 3, 1, Side.SELL, 100, 5, 0),
        (3, kind.TRADE, 3, 2, Side.SELL, 99, 1, 0),
        (4, kind.CANCELLED, 2, 0, 0, 0, 3, CancelReason.REQUESTED),
        (5, kind.REJECTED, 2, 0, 0, 0, 0, RejectReason.UNKNOWN_ID),
    ]
    assert events["kept_priority"].tolist() == [False, False, True] + [False] * 5


def test_process_continues_from_the_current_book():
    book = mms.OrderBook()
    book.submit(1, Side.SELL, OrderType.LIMIT, 100, 5)
    events = book.process(
        requests((Action.SUBMIT, Side.BUY, OrderType.LIMIT, 2, 100, 5))
    )
    assert events["kind"].tolist() == [EventKind.ACCEPTED, EventKind.TRADE]
    assert len(book) == 0


def test_process_accepts_empty_and_strided_arrays():
    book = mms.OrderBook()
    assert len(book.process(requests())) == 0
    rows = requests(
        *[(Action.SUBMIT, Side.BUY, OrderType.LIMIT, i, 100, 1) for i in range(6)]
    )
    assert book.process(rows[::-2])["id"].tolist() == [5, 3, 1]


@pytest.mark.parametrize("field", ["action", "side", "type"])
def test_process_applies_nothing_if_a_row_is_invalid(field):
    book = mms.OrderBook()
    rows = requests(
        (Action.SUBMIT, Side.BUY, OrderType.LIMIT, 1, 100, 5),
        (Action.SUBMIT, Side.BUY, OrderType.LIMIT, 2, 100, 5),
    )
    rows[field][1] = 9
    with pytest.raises(ValueError, match=f"request 1 has an invalid {field}"):
        book.process(rows)
    assert len(book) == 0


def test_process_rejects_other_array_types():
    book = mms.OrderBook()
    with pytest.raises(TypeError):
        book.process(np.zeros(3))
    with pytest.raises(ValueError, match="one-dimensional"):
        book.process(np.zeros((2, 2), dtype=mms.REQUEST_DTYPE))
