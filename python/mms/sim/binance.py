"""Public futures data from Binance's archive. No account or API key is needed.

The archive is described at https://github.com/binance/binance-public-data. Best
quotes (`bookTicker`) are only published for May 2023 to March 2024.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .moments import Tape
from .replay import Recording

# The storage behind https://data.binance.vision.
ARCHIVE = os.environ.get(
    "BINANCE_ARCHIVE",
    "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision",
)


def download(
    symbol: str, day: str, folder: Path, kinds: tuple[str, ...] = ("bookTicker", "aggTrades")
) -> None:
    """Fetch one day of best quotes and trades, and check them against their checksums."""
    folder.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        name = f"{symbol}-{kind}-{day}.zip"
        target = folder / name
        if target.exists():
            continue
        url = f"{ARCHIVE}/data/futures/um/daily/{kind}/{symbol}/{name}"
        with urllib.request.urlopen(f"{url}.CHECKSUM") as response:
            expected = response.read().split()[0].decode()
        with urllib.request.urlopen(url) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"{name} does not match its checksum")
        target.write_bytes(content)


def _read(folder: Path, name: str, columns: list[str]):
    import pandas as pd

    with zipfile.ZipFile(folder / f"{name}.zip") as archive:
        with archive.open(archive.namelist()[0]) as file:
            return pd.read_csv(file, usecols=columns)


def order_costs(symbol: str, day: str, folder: Path, tick: float, lot: float):
    """Size of each market order in lots, and what it paid against the mid in ticks per lot."""
    quotes = _read(
        folder,
        f"{symbol}-bookTicker-{day}",
        ["best_bid_price", "best_ask_price", "transaction_time"],
    ).sort_values("transaction_time", kind="stable")
    trades = _read(
        folder,
        f"{symbol}-aggTrades-{day}",
        ["price", "quantity", "transact_time", "is_buyer_maker"],
    )
    trades["value"] = trades["price"] * trades["quantity"]
    orders = (
        trades.groupby(["transact_time", "is_buyer_maker"], sort=True)[["quantity", "value"]]
        .sum()
        .reset_index()
    )
    before = (
        np.searchsorted(
            quotes["transaction_time"].to_numpy(), orders["transact_time"].to_numpy(), side="left"
        )
        - 1
    )
    known = before >= 0
    mid = (quotes["best_bid_price"] + quotes["best_ask_price"]).to_numpy()[before] / 2
    side = np.where(orders["is_buyer_maker"], -1.0, 1.0)
    cost = side * (orders["value"] / orders["quantity"] - mid).to_numpy() / tick
    return (orders["quantity"].to_numpy() / lot)[known], cost[known]


def depth(symbol: str, day: str, folder: Path, percent: int, lot: float) -> float:
    """Median lots resting within `percent` of the price on one side, over both sides.

    The archive has the depth every 30 seconds (`bookDepth`), from 1% to 5% away.
    """
    rows = _read(folder, f"{symbol}-bookDepth-{day}", ["percentage", "depth"])
    return float(rows.loc[rows["percentage"].abs() == percent, "depth"].median() / lot)


def load(symbol: str, day: str, folder: Path, tick: float, lot: float, step: float) -> Tape:
    """One day as a tape, with prices in ticks and quantities in lots.

    An arriving order that trades with several resting orders shows up as several
    trades with one timestamp, so trades in the same millisecond and direction are
    put back together.
    """
    quotes = _read(
        folder,
        f"{symbol}-bookTicker-{day}",
        ["best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty", "transaction_time"],
    ).sort_values("transaction_time", kind="stable")
    trades = _read(
        folder,
        f"{symbol}-aggTrades-{day}",
        ["price", "quantity", "transact_time", "is_buyer_maker"],
    )
    orders = (
        trades.groupby(["transact_time", "is_buyer_maker"], sort=True)
        .agg(size=("quantity", "sum"), low=("price", "min"), high=("price", "max"))
        .reset_index()
    )
    quote_ms = quotes["transaction_time"].to_numpy()
    bid = np.rint(quotes["best_bid_price"].to_numpy() / tick)
    ask = np.rint(quotes["best_ask_price"].to_numpy() / tick)

    trade_ms = orders["transact_time"].to_numpy()
    side = np.where(orders["is_buyer_maker"], -1.0, 1.0)
    # The last quote before the trade's millisecond, so the trade's own effect is left out.
    before = np.searchsorted(quote_ms, trade_ms, side="left") - 1
    known = before >= 0
    before = before[known]

    start = quote_ms[0]
    time = np.arange(0, (quote_ms[-1] - start) / 1000, step)
    at = np.searchsorted(quote_ms, start + time * 1000, side="right") - 1
    last_price = np.where(side > 0, orders["high"], orders["low"]) / tick
    return Tape(
        step=step,
        bid=bid[at],
        ask=ask[at],
        bid_size=quotes["best_bid_qty"].to_numpy()[at] / lot,
        ask_size=quotes["best_ask_qty"].to_numpy()[at] / lot,
        trade_time=((trade_ms - start) / 1000)[known],
        trade_side=side[known],
        trade_size=(orders["size"].to_numpy() / lot)[known],
        trade_last_price=np.rint(last_price)[known],
        trade_mid=((bid + ask) / 2)[before],
    )


def load_recording(symbol: str, day: str, folder: Path, tick: float, lot: float) -> Recording:
    """One day with every quote and trade, for a replay."""
    quotes = _read(
        folder,
        f"{symbol}-bookTicker-{day}",
        ["best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty", "transaction_time"],
    ).sort_values("transaction_time", kind="stable")
    # Rows of one arriving order come next to each other, in the order they traded.
    trades = _read(
        folder,
        f"{symbol}-aggTrades-{day}",
        ["agg_trade_id", "price", "quantity", "transact_time", "is_buyer_maker"],
    ).sort_values(["transact_time", "is_buyer_maker", "agg_trade_id"])
    start = quotes["transaction_time"].iloc[0]
    trades = trades[trades["transact_time"] > start]
    return Recording(
        quote_time=quotes["transaction_time"].to_numpy() - start,
        bid=np.rint(quotes["best_bid_price"].to_numpy() / tick),
        ask=np.rint(quotes["best_ask_price"].to_numpy() / tick),
        bid_size=quotes["best_bid_qty"].to_numpy() / lot,
        ask_size=quotes["best_ask_qty"].to_numpy() / lot,
        trade_time=trades["transact_time"].to_numpy() - start,
        trade_side=np.where(trades["is_buyer_maker"], -1.0, 1.0),
        trade_price=np.rint(trades["price"].to_numpy() / tick),
        trade_size=trades["quantity"].to_numpy() / lot,
    )
