"""A deliberately simple order book, used to check the C++ one.

It keeps every resting order in one list, oldest first, and searches the whole list
each time. It is slow, but short enough to check by reading.
"""

from dataclasses import dataclass

from mms import Action, CancelReason, EventKind, OrderBook, OrderType, RejectReason, Side


@dataclass
class Order:
    id: int
    side: int
    post_only: bool
    price: int
    quantity: int


class ReferenceBook:
    def __init__(self):
        self.orders = []

    def process(self, requests):
        """Return the same rows as OrderBook.process, as a list of tuples."""
        self.events = []
        for self.request, row in enumerate(requests.tolist()):
            action, side, type, id, price, quantity = row
            if action == Action.SUBMIT:
                self.submit(id, side, type, price, quantity)
            elif action == Action.CANCEL:
                self.cancel(id)
            else:
                self.modify(id, price, quantity)
        return self.events

    def submit(self, id, side, type, price, quantity):
        if not 1 <= quantity <= OrderBook.MAX_QUANTITY:
            return self.reject(id, RejectReason.INVALID_QUANTITY)
        if self.find(id):
            return self.reject(id, RejectReason.DUPLICATE_ID)
        order = Order(id, side, type == OrderType.POST_ONLY, price, quantity)
        if order.post_only and self.best_match(order):
            return self.reject(id, RejectReason.WOULD_TRADE)

        self.emit(EventKind.ACCEPTED, id)
        self.trade(order, any_price=type == OrderType.MARKET)
        if order.quantity == 0:
            return
        if type in (OrderType.LIMIT, OrderType.POST_ONLY):
            self.orders.append(order)
        else:
            self.emit(
                EventKind.CANCELLED, id, quantity=order.quantity, reason=CancelReason.UNFILLED
            )

    def cancel(self, id):
        order = self.find(id)
        if not order:
            return self.reject(id, RejectReason.UNKNOWN_ID)
        self.orders.remove(order)
        self.emit(EventKind.CANCELLED, id, quantity=order.quantity, reason=CancelReason.REQUESTED)

    def modify(self, id, price, quantity):
        order = self.find(id)
        if not order:
            return self.reject(id, RejectReason.UNKNOWN_ID)
        if not 1 <= quantity <= OrderBook.MAX_QUANTITY:
            return self.reject(id, RejectReason.INVALID_QUANTITY)
        moved = Order(id, order.side, order.post_only, price, quantity)
        if moved.post_only and self.best_match(moved):
            return self.reject(id, RejectReason.WOULD_TRADE)

        keeps_priority = price == order.price and quantity <= order.quantity
        self.emit(EventKind.MODIFIED, id, price=price, quantity=quantity, kept=keeps_priority)
        if keeps_priority:
            order.quantity = quantity
            return
        self.orders.remove(order)
        self.trade(moved)
        if moved.quantity > 0:
            self.orders.append(moved)

    def trade(self, taker, any_price=False):
        while taker.quantity > 0 and (maker := self.best_match(taker, any_price)):
            quantity = min(taker.quantity, maker.quantity)
            taker.quantity -= quantity
            maker.quantity -= quantity
            if maker.quantity == 0:
                self.orders.remove(maker)
            self.emit(
                EventKind.TRADE,
                taker.id,
                maker_id=maker.id,
                side=taker.side,
                price=maker.price,
                quantity=quantity,
            )

    def best_match(self, taker, any_price=False):
        """The resting order that `taker` would trade with first, or None."""
        buying = taker.side == Side.BUY
        makers = [
            order
            for order in self.orders
            if order.side != taker.side
            and (
                any_price
                or (order.price <= taker.price if buying else order.price >= taker.price)
            )
        ]
        # min and max return the first of equals, which is the oldest.
        best = min if buying else max
        return best(makers, key=lambda order: order.price, default=None)

    def find(self, id):
        return next((order for order in self.orders if order.id == id), None)

    def reject(self, id, reason):
        self.emit(EventKind.REJECTED, id, reason=reason)

    def emit(self, kind, id, maker_id=0, side=0, price=0, quantity=0, reason=0, kept=False):
        # In the order of the fields in EVENT_DTYPE.
        self.events.append(
            (self.request, kind, side, reason, kept, id, maker_id, price, quantity)
        )
