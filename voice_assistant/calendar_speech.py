"""Deterministic availability readbacks for standalone calendar tool answers."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

TAIPEI = ZoneInfo("Asia/Taipei")
MAX_WINDOWS = 12


def _local(value):
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=TAIPEI) if parsed.tzinfo is None else parsed.astimezone(TAIPEI)


def _date(value):
    return f"{value.strftime('%A, %B')} {value.day}, {value.year}"


def _time(value):
    hour = value.hour % 12 or 12
    minute = f":{value.minute:02d}" if value.minute else ""
    return f"{hour}{minute} {'a.m.' if value.hour < 12 else 'p.m.'}"


def calendar_free_speech(events):
    """Do not replace combined planning/advice or multi-tool answers.

    This owns the spoken dates only when one successful calendar lookup is the
    entire turn. The original model answer remains separately observable.
    """
    if len(events) != 1 or events[0].get("toolName") != "query_calendar":
        return None
    event = events[0]
    result = event.get("result") or {}
    if not isinstance(result, dict):
        return None
    details = result.get("details") or {}
    if not isinstance(details, dict):
        return None
    facts = details.get("facts") or {}
    if not isinstance(facts, dict):
        return None
    if "freeWindows" not in facts or event.get("isError") or result.get("isError"):
        return None
    if details.get("status") not in {"ok", "partial", "stale"}:
        return None
    try:
        as_of = details["asOf"]
        checked = _local(as_of["checkedAt"])
        first = datetime.fromisoformat(as_of["start"]).date()
        last = datetime.fromisoformat(as_of["end"]).date()
        if first > last or not isinstance(facts["freeWindows"], list):
            raise ValueError("Invalid calendar range")
        windows = []
        for window in facts["freeWindows"]:
            start, end = _local(window["start"]), _local(window["end"])
            # The range end is inclusive; an interval may finish at midnight.
            if start >= end or start.date() < first or (end - timedelta(microseconds=1)).date() > last:
                raise ValueError("Calendar interval outside returned range")
            start = max(start, checked)
            # Never advertise even a fraction of a busy minute as available.
            if start.second or start.microsecond:
                start = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
            end = end.replace(second=0, microsecond=0)
            if start >= end:
                continue
            span = (f"{_date(start)}, from {_time(start)} to {_time(end)}" if start.date() == end.date()
                    else f"from {_date(start)} at {_time(start)} to {_date(end)} at {_time(end)}")
            windows.append(span)
        text = ("Your remaining free windows in Asia/Taipei are: " + "; ".join(windows[:MAX_WINDOWS]).rstrip(".") + "."
                if windows else "There are no remaining full-minute free windows in the returned calendar range.")
        if len(windows) > MAX_WINDOWS or facts.get("truncated"):
            text += " This list is incomplete; more windows may not be shown."
        if details["status"] in {"partial", "stale"}:
            text += " These calendar results are " + details["status"] + "; missing events or later changes may affect availability."
        warnings = details.get("warnings", [])
        if any("Google Calendar" in str(warning) for warning in warnings):
            text += " Google Calendar could not be fully checked; these windows come from the saved plan."
        return text
    except (KeyError, TypeError, ValueError, OverflowError):
        return "I couldn't verify the calendar dates and free windows. Please check the calendar before making plans."
