"""Local read-only tools for fictional requests."""
import re
import subprocess
import sys
from pathlib import Path
from voice_assistant.calendar_speech import calendar_free_speech


def respond(text):
    # Deliberately narrow commands. Never send arbitrary text to a shell.
    request = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    if request in {"when am i free", "check my calendar", "show my calendar"}:
        day = "2027-03-15"
        details = {"status": "ok", "asOf": {"start": day, "end": day,
                   "checkedAt": day + "T09:15:14+08:00"},
                   "facts": {"freeWindows": [{"start": day + "T09:00", "end": day + "T10:00"}]}}
        return calendar_free_speech([{"toolName": "query_calendar", "result": {"details": details}}])
    if re.search(r"\b(spent|spend|paid|pay|expense|bought|record|add|log)\b", request):
        return subprocess.check_output(
            ["node", str(Path(__file__).with_name("expense.ts")), text],
            text=True, timeout=5).strip()
    return "Try asking when am I free, or say I spent 120 on lunch."


if __name__ == "__main__":
    for sentence in sys.argv[1:] or ["When am I free?", "I spent 120 on lunch", "I might spend 120 on lunch"]:
        print("You:", sentence)
        print("Kiki:", respond(sentence))
