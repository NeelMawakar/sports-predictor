from datetime import date

import pytest
import requests
import responses

from predictor import sources
from predictor.sources import SourceError, download, source_files

TODAY = date(2026, 12, 6)
NFL_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.parquet"


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    waits = []
    monkeypatch.setattr(sources.time, "sleep", waits.append)
    return waits


def files_in(folder):
    return sorted(path.name for path in folder.rglob("*") if path.is_file())


def test_file_lists():
    base = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
    nba, nhl = source_files("nba", TODAY), source_files("nhl", TODAY)
    assert nba[0].url == f"{base}/espn_nba_schedules/nba_schedule_master.parquet"
    assert [f.path for f in nba[1:3]] == [
        "nba/player_box_2002.parquet",
        "nba/player_box_2003.parquet",
    ]
    assert nba[-1].path == "nba/player_box_2027.parquet" and nba[-1].may_be_missing
    assert nba[-1].url == f"{base}/espn_nba_player_boxscores/player_box_2027.parquet"
    assert not any(f.may_be_missing for f in nba[:-1])
    assert [f.path for f in nhl] == [
        "nhl/nhl_schedule_master.parquet",
        "nhl/nhl_schedule_2015.parquet",
        "nhl/nhl_schedule_2027.parquet",
    ]
    assert nhl[1].url == f"{base}/nhl_schedules/nhl_schedule_2015.parquet"
    assert [f.may_be_missing for f in nhl] == [False, False, True]
    summer = [f.path for f in source_files("nhl", date(2026, 6, 1))]
    assert summer == ["nhl/nhl_schedule_master.parquet", "nhl/nhl_schedule_2015.parquet"]

    mlb = source_files("mlb", TODAY)
    assert (mlb[0].path, mlb[-1].path) == (
        "mlb/mlb_schedule_1997.parquet",
        "mlb/mlb_schedule_2026.parquet",
    )
    assert mlb[0].url == f"{base}/mlb_schedules/mlb_schedule_1997.parquet"

    epl = source_files("epl", TODAY)
    assert (epl[0].path, epl[-1].path) == ("epl/2010-11.json", "epl/2026-27.json")
    assert epl[0].url.endswith("/football.json/master/2010-11/en.1.json")
    assert [f.path for f in epl if f.may_be_missing] == ["epl/2026-27.json"]
    assert source_files("epl", date(2026, 6, 30))[-1].path == "epl/2025-26.json"


def test_unknown_league(tmp_path):
    with pytest.raises(SourceError, match="xfl"):
        download(tmp_path, ["xfl"])


@responses.activate
def test_downloads_once_unless_refreshed(tmp_path):
    responses.get(NFL_URL, body=b"first")
    responses.get(NFL_URL, body=b"second")
    target = tmp_path / "nfl" / "games.parquet"

    download(tmp_path, ["nfl"])
    download(tmp_path, ["nfl"])
    assert target.read_bytes() == b"first"
    assert len(responses.calls) == 1

    download(tmp_path, ["nfl"], refresh=True)
    assert target.read_bytes() == b"second"
    assert files_in(tmp_path) == ["games.parquet"]


@responses.activate
def test_retries_network_errors_and_server_errors(tmp_path, waits):
    responses.get(NFL_URL, body=requests.ConnectionError("reset"))
    responses.get(NFL_URL, status=503)
    responses.get(NFL_URL, body=b"data")
    download(tmp_path, ["nfl"])
    assert (tmp_path / "nfl" / "games.parquet").read_bytes() == b"data"
    assert waits == [1, 2]


@responses.activate
def test_gives_up_and_keeps_the_old_file(tmp_path):
    target = tmp_path / "nfl" / "games.parquet"
    target.parent.mkdir()
    target.write_bytes(b"old")
    responses.get(NFL_URL, status=502)
    with pytest.raises(SourceError, match="games.parquet: HTTP 502"):
        download(tmp_path, ["nfl"], refresh=True)
    assert len(responses.calls) == sources.ATTEMPTS
    assert target.read_bytes() == b"old"


@responses.activate
def test_interrupted_download_leaves_nothing_behind(tmp_path, monkeypatch):
    def interrupted(self, size):
        yield b"half"
        raise requests.exceptions.ChunkedEncodingError("connection broken")

    monkeypatch.setattr(requests.Response, "iter_content", interrupted)
    responses.get(NFL_URL, body=b"half and half")
    with pytest.raises(SourceError, match="connection broken"):
        download(tmp_path, ["nfl"])
    assert files_in(tmp_path) == []


@responses.activate
def test_client_errors_are_not_retried(tmp_path):
    responses.get(NFL_URL, status=404)
    with pytest.raises(SourceError, match="HTTP 404"):
        download(tmp_path, ["nfl"])
    assert len(responses.calls) == 1


@responses.activate
@pytest.mark.parametrize("league", ["epl", "mlb"])
def test_only_the_newest_season_may_be_missing(tmp_path, league):
    *older, newest = source_files(league, TODAY)
    for file in older:
        responses.get(file.url, body=b"{}")
    responses.get(newest.url, status=404)
    download(tmp_path, [league], today=TODAY)
    assert len(files_in(tmp_path)) == len(older)

    responses.replace(responses.GET, older[-1].url, status=404)
    with pytest.raises(SourceError, match="HTTP 404"):
        download(tmp_path, [league], refresh=True, today=TODAY)
