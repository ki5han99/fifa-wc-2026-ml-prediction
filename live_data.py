"""
live_data.py
FIFA World Cup 2026 — Live Data Fetcher
=============================================================
Pulls real, in-progress tournament data from football-data.org
(competition code "WC") so the simulator can seed the group
stage with actual results and only Monte-Carlo-simulate the
fixtures that haven't been played yet.

Requires FOOTBALL_DATA_ORG_KEY, read from the environment or a
local .env file (never committed — see .gitignore).
"""

import os
import json
import urllib.request
import urllib.error
from typing import Dict, List, Optional

API_BASE = "https://api.football-data.org/v4"
COMPETITION = "WC"

# football-data.org uses slightly different team names than TEAMS_RAW
TEAM_NAME_MAP = {
    "Czechia": "Czech Republic",
    "Cape Verde Islands": "Cape Verde",
    "Congo DR": "DR Congo",
}


def _load_env_file(path: str = ".env") -> None:
    """Minimal .env loader — sets os.environ without adding a dependency."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def _api_get(path: str) -> Optional[dict]:
    """GET a football-data.org endpoint. Returns None on any failure."""
    _load_env_file()
    token = os.environ.get("FOOTBALL_DATA_ORG_KEY")
    if not token:
        return None

    url = f"{API_BASE}{path}"
    req = urllib.request.Request(url, headers={"X-Auth-Token": token})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError):
        return None


def _normalize_team(name: str) -> str:
    return TEAM_NAME_MAP.get(name, name)


def fetch_finished_matches() -> List[dict]:
    """
    Returns a list of completed matches:
    [{"group": "A", "home": "Mexico", "away": "South Africa",
      "home_goals": 2, "away_goals": 0, "stage": "GROUP_STAGE"}, ...]
    Empty list if the API is unavailable.
    """
    data = _api_get(f"/competitions/{COMPETITION}/matches?status=FINISHED")
    if not data:
        return []

    matches = []
    for m in data.get("matches", []):
        group_raw = m.get("group") or ""
        group = group_raw.replace("GROUP_", "") if group_raw.startswith("GROUP_") else None
        score = m.get("score", {}).get("fullTime", {})
        if score.get("home") is None or score.get("away") is None:
            continue
        matches.append({
            "group": group,
            "home": _normalize_team(m["homeTeam"]["name"]),
            "away": _normalize_team(m["awayTeam"]["name"]),
            "home_goals": score["home"],
            "away_goals": score["away"],
            "stage": m.get("stage"),
        })
    return matches


def get_group_stage_state(groups: Dict[str, List[str]]) -> Dict[str, dict]:
    """
    Seeds each group's standings from real completed matches.

    Returns: {
      group_id: {
        "standings": {team: {"pts": int, "gd": int, "gs": int}},
        "played_pairs": set of frozenset({team1, team2}) already played,
      }
    }
    Groups with no live data available start from a clean zero state
    with an empty played_pairs set, so the simulator falls back to
    simulating every fixture as before.
    """
    finished = fetch_finished_matches()
    finished_by_group = [m for m in finished if m["group"] in groups and m["stage"] == "GROUP_STAGE"]

    state = {}
    for grp_id, teams in groups.items():
        standings = {t: {"pts": 0, "gd": 0, "gs": 0} for t in teams}
        played_pairs = set()

        for m in finished_by_group:
            if m["group"] != grp_id:
                continue
            home, away = m["home"], m["away"]
            if home not in standings or away not in standings:
                continue

            gh, ga = m["home_goals"], m["away_goals"]
            standings[home]["gd"] += gh - ga
            standings[away]["gd"] += ga - gh
            standings[home]["gs"] += gh
            standings[away]["gs"] += ga

            if gh > ga:
                standings[home]["pts"] += 3
            elif gh < ga:
                standings[away]["pts"] += 3
            else:
                standings[home]["pts"] += 1
                standings[away]["pts"] += 1

            played_pairs.add(frozenset((home, away)))

        state[grp_id] = {"standings": standings, "played_pairs": played_pairs}

    return state


if __name__ == "__main__":
    from simulation import GROUPS

    print("Fetching live World Cup 2026 group stage data...\n")
    state = get_group_stage_state(GROUPS)
    for grp_id, info in state.items():
        played = len(info["played_pairs"])
        print(f"Group {grp_id}: {played} match(es) played")
        for team, s in sorted(info["standings"].items(), key=lambda x: (-x[1]["pts"], -x[1]["gd"])):
            if s["pts"] or s["gd"] or s["gs"]:
                print(f"    {team:20s} pts={s['pts']}  gd={s['gd']:+d}  gs={s['gs']}")
