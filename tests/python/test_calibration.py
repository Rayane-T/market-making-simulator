import hashlib
import io
import zipfile
from dataclasses import replace

import numpy as np
import pytest
from test_market import PARAMS

from mms.sim import binance
from mms.sim.calibration import BOUNDS, _decode, _encode, distance, targets
from mms.sim.forecast import FEATURES, Forecast, feature_table, training_rows
from mms.sim.market import simulate
from mms.sim.moments import Tape, markout, moments, resting_edge


def make_tape(mid, trades=()):
    mid = np.asarray(mid, dtype=float)
    time, side, before = np.array(trades, dtype=float).reshape(-1, 3).T
    size = np.full(len(mid), 5.0)
    return Tape(0.1, mid - 1, mid + 1, size, size, time, side, size[: len(time)], before, before)


def test_markout_is_signed_by_the_trade():
    tape = make_tape([100] * 10 + [103] * 11, [(0.5, 1, 100), (0.5, -1, 100), (1.9, 1, 103)])
    # The last trade has no price half a second later, so it is left out.
    assert markout(tape, 0.5).tolist() == [3, -3]
    assert markout(tape, 0.1).tolist() == [0, 0, 0]


def test_features_use_only_the_past():
    tape = Tape.from_result(simulate(PARAMS, 1, 120))
    cut = 600
    shorter = Tape(
        tape.step,
        tape.bid[:cut],
        tape.ask[:cut],
        tape.bid_size[:cut],
        tape.ask_size[:cut],
        *(getattr(tape, f"trade_{n}") for n in ("time", "side", "size", "last_price", "mid")),
    )
    table = feature_table(tape)
    assert table.shape == (len(tape.bid), len(FEATURES))
    np.testing.assert_array_equal(table[:cut], feature_table(shorter))


def test_forecast_recovers_a_known_rule():
    tape = Tape.from_result(simulate(PARAMS, 2, 600))
    inputs, moves = training_rows(tape, 5.0)
    assert len(inputs) == len(moves)
    fitted = Forecast.fit([tape], 5.0)
    assert 0 <= fitted.r_squared([tape]) < 1
    # Least squares cannot be beaten on its own data.
    other = replace(fitted, weights=tuple(w * 1.1 for w in fitted.weights))
    assert fitted.r_squared([tape]) >= other.r_squared([tape])


def test_distance_is_zero_only_on_target():
    days = [moments(Tape.from_result(simulate(PARAMS, seed, 600))) for seed in (3, 4)]
    target = targets(days)
    centre = {name: mean for name, (mean, _) in target.items()}
    assert distance(centre, target) == 0
    assert distance(days[0], target) > 0


def test_search_space_round_trip():
    assert _decode(_encode(PARAMS)).__dict__ == pytest.approx(PARAMS.__dict__)
    assert len(_encode(PARAMS)) == len(BOUNDS)


def write_zip(path, name, text):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name, text)


def test_loading_a_day(tmp_path):
    pytest.importorskip("pandas")
    # Rows out of order, as in the archive, and one order that trades at two prices.
    write_zip(
        tmp_path / "X-bookTicker-d.zip",
        "X.csv",
        "update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time\n"
        "2,1.01,3,1.03,4,1500,1500\n"
        "1,1.00,1,1.02,2,1000,1000\n",
    )
    write_zip(
        tmp_path / "X-aggTrades-d.zip",
        "X.csv",
        "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
        "1,1.02,2,1,1,1500,false\n"
        "2,1.03,1,2,2,1500,false\n",
    )
    tape = binance.load("X", "d", tmp_path, tick=0.01, lot=0.1, step=0.1)
    assert tape.bid.tolist() == [100] * 5
    assert tape.trade_time.tolist() == [0.5]
    assert tape.trade_side.tolist() == [1]
    assert tape.trade_size.tolist() == pytest.approx([30])
    assert tape.trade_last_price.tolist() == [103]
    # The quote stamped with the trade's own millisecond already shows its effect.
    assert tape.trade_mid.tolist() == [101]


def test_download_rejects_a_bad_checksum(tmp_path, monkeypatch):
    content = b"data"

    def urlopen(url):
        digest = hashlib.sha256(b"other").hexdigest()
        return io.BytesIO(f"{digest}  x".encode() if url.endswith("CHECKSUM") else content)

    monkeypatch.setattr(binance.urllib.request, "urlopen", urlopen)
    with pytest.raises(ValueError, match="checksum"):
        binance.download("X", "d", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_resting_edge_counts_only_orders_that_reach_the_price():
    mid = [100] * 10 + [103] * 10
    tape = make_tape(mid, [(0.5, 1, 100), (0.6, 1, 100)])
    # The first order pays 4 ticks above the mid, and the second only 1.
    tape = replace(tape, trade_last_price=np.array([104.0, 101.0]))
    assert resting_edge(tape, 4, horizon=1.0) == 1
    assert resting_edge(tape, 1, horizon=1.0) == -2
    assert np.isnan(resting_edge(tape, 5, horizon=1.0))
