from copy import deepcopy

from voice_assistant.calendar_speech import calendar_free_speech


def event(windows=None, **changes):
    details = {
        "status": "partial", "asOf": {"checkedAt": "2054-10-04T09:08:06", "start": "2054-09-28", "end": "2054-10-04"},
        "facts": {"freeWindows": windows if windows is not None else [
            {"start": "2054-09-28T06:00:00", "end": "2054-09-28T23:00:00"},
            {"start": "2054-10-04T10:22:30.123000", "end": "2054-10-04T23:00:00"},
        ], "truncated": False},
        "warnings": ["Google Calendar was unavailable; results use only the saved plan."],
    }
    details.update(changes)
    return {"toolName": "query_calendar", "result": {"details": details}}


def test_sunday_does_not_shift_past_weekdays_to_next_week():
    answer = calendar_free_speech([event()])
    assert "Sunday, October 4, 2054, from 10:23 a.m. to 11 p.m." in answer
    assert "October 5" not in answer and "September 28" not in answer
    assert "partial" in answer and "saved plan" in answer


def test_month_boundary_overnight_and_offset_conversion():
    answer = calendar_free_speech([event(
        [{"start": "2054-09-30T15:30:00Z", "end": "2054-09-30T17:00:00Z"}],
        asOf={"checkedAt": "2054-09-30T15:00:00Z", "start": "2054-09-30", "end": "2054-10-01"},
        status="ok", warnings=[],
    )])
    assert "Wednesday, September 30, 2054 at 11:30 p.m." in answer
    assert "Thursday, October 1, 2054 at 1 a.m." in answer


def test_current_window_clips_to_check_time_and_never_rounds_into_busy_minutes():
    answer = calendar_free_speech([event([
        {"start": "2054-10-04T06:00:00", "end": "2054-10-04T10:22:58"},
    ])])
    assert "from 9:09 a.m. to 10:22 a.m." in answer


def test_no_future_windows_stale_and_truncated_are_qualified():
    answer = calendar_free_speech([event([], status="stale", facts={"freeWindows": [], "truncated": True})])
    assert "no remaining" in answer and "stale" in answer and "incomplete" in answer


def test_malformed_or_out_of_range_intervals_fail_closed():
    for window in [
        {"start": "2054-10-05T06:00:00", "end": "2054-10-05T23:00:00"},
        {"start": "bad", "end": "2054-10-04T23:00:00"},
        {"start": "2054-10-04T23:00:00", "end": "2054-10-04T06:00:00"},
    ]:
        assert "couldn't verify" in calendar_free_speech([event([window])])


def test_combined_tools_other_operations_and_failures_are_not_replaced():
    assert calendar_free_speech([event(), {"toolName": "query_training"}]) is None
    assert calendar_free_speech([event(facts={"next": None})]) is None
    failed = deepcopy(event())
    failed["isError"] = True
    assert calendar_free_speech([failed]) is None
    assert calendar_free_speech([]) is None


def test_large_window_lists_are_bounded_and_disclosed():
    windows = [{"start": f"2054-10-04T{hour:02d}:00:00", "end": f"2054-10-04T{hour:02d}:30:00"}
               for hour in range(10, 23)]
    answer = calendar_free_speech([event(windows)])
    assert answer.count("Sunday, October 4") == 12
    assert "incomplete" in answer
