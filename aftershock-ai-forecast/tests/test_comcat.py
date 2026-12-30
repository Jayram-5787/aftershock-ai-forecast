from datetime import datetime, timedelta

import httpx
import pytest

from aftershock.ingest.comcat import ComCat

T0 = datetime(2020, 1, 1)
T1 = datetime(2020, 1, 8, 23, 30)
# One fake event per hour (192 in total), so counts are exact for any window.
EVENTS = [T0 + timedelta(hours=h) for h in range(8 * 24)]


def _fake_comcat(request: httpx.Request) -> httpx.Response:
    p = request.url.params
    a = datetime.fromisoformat(p["starttime"])
    b = datetime.fromisoformat(p["endtime"])
    hits = [t for t in EVENTS if a <= t <= b]  # FDSN treats both ends as inclusive
    if request.url.path.endswith("/count"):
        return httpx.Response(200, json={"count": len(hits), "maxAllowed": 20000})
    if len(hits) > 50:
        return httpx.Response(400, text="exceeds search limit")
    lines = ["time,latitude,longitude,depth,mag,id"]
    lines += [f"{t.isoformat()}Z,0,0,10,3.0,ev{t:%d%H}" for t in hits]
    return httpx.Response(200, text="\n".join(lines) + "\n")


def _client():
    return ComCat(
        cache_dir=None, client=httpx.Client(transport=httpx.MockTransport(_fake_comcat)), limit=50
    )


def test_windows_split_until_each_fits_and_stay_in_order():
    wins = list(_client().windows(T0, T1))
    assert len(wins) > 1
    assert wins[0][0] == T0 and wins[-1][1] == T1
    assert all(w1[1] == w2[0] for w1, w2 in zip(wins, wins[1:], strict=False))


def test_events_returns_every_event_once():
    df = _client().events(T0, T1)
    assert len(df) == len(EVENTS) == 192
    assert df.id.is_unique
    assert df.time.is_monotonic_increasing


@pytest.mark.network
def test_live_paging_matches_count(tmp_path):
    cc = ComCat(cache_dir=tmp_path)
    start, end = datetime(2015, 1, 1), datetime(2015, 3, 15)
    expected = cc.count(start, end)
    assert expected > 20_000, "pick a window that really exceeds the API cap"
    df = cc.events(start, end)
    assert df.id.is_unique
    # Catalog edits between calls can shift the total slightly; allow a handful.
    assert abs(len(df) - expected) <= 5


def test_repeat_search_uses_cached_counts_and_csv(tmp_path):
    with httpx.Client(transport=httpx.MockTransport(_fake_comcat)) as client:
        live = ComCat(cache_dir=tmp_path, client=client, limit=50)
        expected = live.events(T0, T1)

    def block(request):
        pytest.fail(f"Unexpected request to {request.url}")

    with httpx.Client(transport=httpx.MockTransport(block)) as client:
        offline = ComCat(cache_dir=tmp_path, client=client, limit=50)
        assert offline.events(T0, T1).equals(expected)
