"""Tests for per-person alerts, the textbee request and .env loading (no sound, no network)."""

import io
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

ALERT_VARS = ("TEXTBEE_API_KEY", "ALERT_TO")
for _var in ALERT_VARS:
    os.environ.pop(_var, None)  # force dry-run (tests never load the real .env)

from phase5_fall_detection_system import alert_system
from phase5_fall_detection_system.alert_system import AlertManager, load_env
from phase5_fall_detection_system.fall_classifier import FallState


def manager(**kw):
    return AlertManager(alarm_seconds=0, log_path=None, **kw)


def fall(a, track_id=1, people_down=None, now=0.0):
    """Person goes FALLING then FALLEN; True if either step started an alert."""
    first = a.update(FallState.FALLING, .8, "x", track_id=track_id, people_down=people_down, now=now)
    second = a.update(FallState.FALLEN, .9, "x", track_id=track_id, people_down=people_down, now=now)
    return first or second


def test_falling_alerts_at_once():
    """FALLING alone starts the alert: own clips + datasets catch more falls than FALLEN-only."""
    a = manager()
    assert a.update(FallState.FALLING, .8, "x", now=0.0)
    assert a.alerts_sent[-1]["status"] == "pending"


def test_falling_then_fallen_is_one_alert():
    a = manager()
    assert a.update(FallState.FALLING, .8, "x", now=0.0)
    assert not a.update(FallState.FALLEN, .9, "x", now=0.5)
    assert len(a.alerts_sent) == 1


def test_falling_that_clears_then_fallen_is_cooled_down():
    """Detector flips FALLING -> NORMAL -> FALLEN in one fall: still one SMS."""
    a = manager()
    a.update(FallState.FALLING, .8, "x", now=0.0)
    a.update(FallState.NORMAL, now=1.0)
    assert not a.update(FallState.FALLEN, .9, "x", now=2.0)
    assert len(a.alerts_sent) == 1


def test_alert_waits_for_cancel_window_then_sends():
    a = manager(cancel_s=10.0)
    assert fall(a, now=0.0)
    rec = a.alerts_sent[-1]
    assert rec["status"] == "pending"
    a.tick(now=9.9)
    assert rec["status"] == "pending"   # still inside the "I'm OK" window
    a.tick(now=10.0)
    assert rec["status"] == "sent"


def test_im_ok_cancels_pending_sms():
    a = manager(cancel_s=10.0)
    fall(a, now=0.0)
    assert a.cancel() == 1
    a.tick(now=20.0)
    assert a.alerts_sent[-1]["status"] == "cancelled"


def test_cancel_does_not_touch_sent_alerts():
    a = manager(cancel_s=10.0)
    fall(a, now=0.0)
    a.tick(now=10.0)
    assert a.cancel() == 0
    assert a.alerts_sent[-1]["status"] == "sent"


def test_each_person_alerts_once():
    a = manager(location="Ward 3")
    assert fall(a, track_id=1, people_down=[1])
    assert not a.update(FallState.FALLEN, .9, "x", track_id=1, people_down=[1], now=0.5)  # still down
    assert fall(a, track_id=2, people_down=[1, 2])   # other person
    assert len(a.alerts_sent) == 2


def test_cooldown_is_per_person():
    a = manager()
    fall(a, track_id=1, now=0.0)
    a.update(FallState.NORMAL, track_id=1, now=5.0)
    assert not fall(a, track_id=1, now=30.0)  # within 60 s
    assert fall(a, track_id=2, now=30.0)


def test_alert_lists_people_down():
    a = manager(location="Ward 3")
    fall(a, track_id=2, people_down=[1, 2])
    rec = a.alerts_sent[-1]
    msg = rec["message"]
    assert "Ward 3" in msg and "P2 may have fallen" in msg and "People down: 2 (P1, P2)" in msg, msg
    assert rec["track_id"] == 2 and rec["people_down"] == [1, 2]


def test_fallen_without_falling_alerts_once():
    """A person who reaches FALLEN without FALLING (found lying) still alerts."""
    a = manager()
    assert a.update(FallState.FALLEN, .9, "sustained", track_id=3, people_down=[3], now=0.0)
    assert not a.update(FallState.FALLEN, .9, "sustained", track_id=3, now=0.1)
    assert len(a.alerts_sent) == 1


def test_single_person_defaults_still_work():
    a = manager()
    assert a.update(FallState.FALLEN, .9, "x")
    assert "People down: 1 (P1)" in a.alerts_sent[-1]["message"]


def textbee_manager():
    """Manager with textbee env vars set; env restored before returning."""
    os.environ.update({"TEXTBEE_API_KEY": "key123", "ALERT_TO": "+923001234567, +923007654321"})
    try:
        return manager()
    finally:
        for var in ALERT_VARS:
            os.environ.pop(var, None)


class FakeResponse(io.BytesIO):
    status = 201

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def with_fake_urlopen(fake, fn):
    real = alert_system.urllib.request.urlopen
    alert_system.urllib.request.urlopen = fake
    try:
        return fn()
    finally:
        alert_system.urllib.request.urlopen = real


def test_pause_blocks_new_alerts():
    """P key (prayer): a prostration while paused raises no alarm and no SMS."""
    a = manager(pause_s=900)
    assert a.toggle_pause(now=0.0)
    assert not fall(a, now=10.0)
    assert a.alerts_sent == [] and a.pause_left(now=10.0) == 890.0


def test_resume_ends_pause_and_alerts_person_still_down():
    """A fall during the pause is not lost: whoever is still down on resume is alerted."""
    a = manager(pause_s=900)
    a.toggle_pause(now=0.0)
    fall(a, now=10.0)                                  # during the pause: nothing
    assert not a.toggle_pause(now=20.0)                # P again: resumed
    assert a.pause_left(now=20.0) == 0.0
    assert a.update(FallState.FALLEN, .9, "x", now=20.5)
    assert len(a.alerts_sent) == 1


def test_pause_runs_out_by_itself():
    a = manager(pause_s=900)
    a.toggle_pause(now=0.0)
    a.update(FallState.FALLEN, .9, "x", now=100.0)    # down during the pause
    assert a.pause_left(now=899.0) == 1.0
    assert a.update(FallState.FALLEN, .9, "x", now=901.0)   # pause over, still down
    assert a.pause_left(now=901.0) == 0.0


def test_pause_keeps_pending_sms():
    """P is not "I'm OK": an SMS already counting down is still sent (O cancels it)."""
    a = manager(cancel_s=10.0, pause_s=900)
    assert fall(a, now=0.0)
    a.toggle_pause(now=1.0)
    sent = []
    a._send_all = lambda message, record: sent.append(record)
    a.tick(now=11.0)
    assert a.alerts_sent[-1]["status"] == "sent"


def stand(a, times, track_id=1, standing=True):
    """Person reported back on their feet (state NORMAL) at each time."""
    for t in times:
        a.update(FallState.NORMAL, track_id=track_id, now=t, standing=standing)


def test_standing_2s_in_window_cancels_as_got_up():
    a = manager(cancel_s=10.0)
    fall(a, track_id=1, now=0.0)
    stand(a, [3.0, 3.5, 4.0, 4.5, 5.0])
    rec = a.alerts_sent[-1]
    assert rec["status"] == "got_up", rec["status"]
    a.tick(now=11.0)
    assert rec["status"] == "got_up" and rec["results"] == []


def test_standing_1s_then_sms_sent():
    a = manager(cancel_s=10.0)
    fall(a, now=0.0)
    stand(a, [3.0, 3.5, 4.0])
    stand(a, [4.5], standing=False)
    a._send_all = lambda message, record: None
    a.tick(now=10.1)
    assert a.alerts_sent[-1]["status"] == "sent"


def test_upright_torso_without_legs_still_sends():
    a = manager(cancel_s=10.0)
    fall(a, now=0.0)
    stand(a, [3.0, 3.5, 4.0, 4.5, 5.0, 5.5], standing=False)
    a._send_all = lambda message, record: None
    a.tick(now=10.1)
    assert a.alerts_sent[-1]["status"] == "sent"


def test_standing_after_window_does_nothing():
    a = manager(cancel_s=10.0)
    fall(a, now=0.0)
    a._send_all = lambda message, record: None
    a.tick(now=10.1)
    stand(a, [11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0])
    assert a.alerts_sent[-1]["status"] == "sent"


def test_got_up_is_per_person():
    a = manager(cancel_s=10.0)
    fall(a, track_id=1, people_down=[1, 2], now=0.0)
    fall(a, track_id=2, people_down=[1, 2], now=0.0)
    stand(a, [3.0, 3.5, 4.0, 4.5, 5.0], track_id=2)
    a._send_all = lambda message, record: None
    a.tick(now=10.1)
    status = {r["track_id"]: r["status"] for r in a.alerts_sent}
    assert status == {1: "sent", 2: "got_up"}, status


def test_refall_after_got_up_alerts_again():
    a = manager(cancel_s=10.0)
    fall(a, now=0.0)
    stand(a, [3.0, 3.5, 4.0, 4.5, 5.0])
    assert fall(a, now=20.0)  # inside the 60 s cooldown, but they got up in between
    a._send_all = lambda message, record: None
    a.tick(now=30.1)
    assert [r["status"] for r in a.alerts_sent] == ["got_up", "sent"]


def test_sent_alert_keeps_cooldown():
    a = manager(cancel_s=10.0)
    fall(a, now=0.0)
    a._send_all = lambda message, record: None
    a.tick(now=10.1)
    stand(a, [11.0, 11.5, 12.0, 12.5, 13.0])  # standing after the SMS went: no reset
    assert not fall(a, now=20.0)


def test_standing_gap_breaks_continuity():
    a = manager(cancel_s=10.0)
    fall(a, now=0.0)
    stand(a, [3.0, 4.0, 4.6, 5.1])
    assert a.alerts_sent[-1]["status"] == "pending"


def test_send_pending_now():
    a = manager(cancel_s=10.0)
    fall(a, now=0.0)
    a._send_all = lambda message, record: None
    assert a.send_pending_now(now=1.0) == 1
    assert a.alerts_sent[-1]["status"] == "sent"


def test_send_pending_now_wait_joins_sends():
    import time
    a = manager(cancel_s=10.0)
    fall(a, now=0.0)

    def slow(message, record):
        time.sleep(0.3)
        record["results"].append("done")
    a._send_all = slow
    assert a.send_pending_now(now=1.0, wait_s=5.0) == 1
    assert a.alerts_sent[-1]["results"] == ["done"]


def test_send_pending_now_wait_is_bounded():
    import time
    a = manager(cancel_s=10.0)
    fall(a, now=0.0)
    a._send_all = lambda message, record: time.sleep(2.0)
    start = time.monotonic()
    a.send_pending_now(now=1.0, wait_s=0.2)
    assert time.monotonic() - start < 1.0


def test_recipients_override_env():
    os.environ["ALERT_TO"] = "+920000000000"
    try:
        m = manager(recipients=["+923001234567"])
    finally:
        os.environ.pop("ALERT_TO", None)
    assert m.recipients == ["+923001234567"]


def test_trigger_test_prefix():
    a = manager()
    a._send_all = lambda message, record: None
    a.trigger(test=True)
    assert a.alerts_sent[-1]["message"].startswith("TEST — not a real fall. ")


def test_dry_run_without_env_vars():
    assert manager().dry_run


def test_textbee_vars_enable_live_mode():
    a = textbee_manager()
    assert not a.dry_run
    assert a.recipients == ["+923001234567", "+923007654321"]


def test_textbee_request_format():
    """textbee: POST api.textbee.dev/.../send-sms, x-api-key, JSON recipients + message."""
    a = textbee_manager()
    seen = {}

    def fake(req, timeout):
        seen["url"], seen["method"] = req.full_url, req.get_method()
        seen["key"] = req.get_header("X-api-key")
        seen["type"] = req.get_header("Content-type")
        seen["body"] = json.loads(req.data.decode())
        return FakeResponse(b'{"data": {"success": true}}')

    result = with_fake_urlopen(fake, lambda: a._send_textbee("hello"))
    assert seen["url"] == "https://api.textbee.dev/api/v1/gateway/send-sms", seen["url"]
    assert seen["method"] == "POST" and seen["key"] == "key123"
    assert seen["type"] == "application/json"
    assert seen["body"] == {"recipients": ["+923001234567", "+923007654321"], "message": "hello"}
    assert result == {"to": a.recipients, "status": 201}


def test_no_internet_is_recorded_not_raised():
    a = textbee_manager()

    def fake(req, timeout):
        raise urllib.error.URLError("no internet")

    result = with_fake_urlopen(fake, lambda: a._send_textbee("hello"))
    assert result["status"] == "error" and "no internet" in result["error"]


def test_load_env_reads_file_without_overriding():
    path = Path(tempfile.mkdtemp()) / ".env"
    path.write_text('# comment\n\nTEXTBEE_API_KEY="abc"\nALERT_TO=+923001234567\n')
    os.environ["ALERT_TO"] = "+920000000000"  # already set: must win over the file
    try:
        load_env(path)
        assert os.environ["TEXTBEE_API_KEY"] == "abc"
        assert os.environ["ALERT_TO"] == "+920000000000"
    finally:
        for var in ALERT_VARS:
            os.environ.pop(var, None)


def test_load_env_missing_file_is_ignored():
    load_env(Path(tempfile.mkdtemp()) / "no.env")
    assert "TEXTBEE_API_KEY" not in os.environ


class _SlowStatus(dict):
    """Record whose status read yields the thread, to widen a check-then-set race."""

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if key == "status":
            time.sleep(0.005)  # the value read is now stale for 5 ms
        return value


def test_cancel_racing_tick_never_sends_a_cancelled_sms():
    """'I'm OK' (web thread) vs tick() (detection thread): either cancelled and never sent,
    or sent and cancel() reports 0 dropped."""
    for _ in range(30):
        a = manager(cancel_s=10.0)
        fall(a, now=0.0)
        a.alerts_sent[0] = _SlowStatus(a.alerts_sent[0])
        sends, dropped = [], []
        a._send_all = lambda text, record: sends.append(record)  # counts send threads started
        ticker = threading.Thread(target=a.tick, kwargs={"now": 100.0})
        canceller = threading.Thread(target=lambda: dropped.append(a.cancel()))
        ticker.start()
        canceller.start()
        ticker.join()
        canceller.join()
        time.sleep(0.01)  # let a started send thread run
        status = dict.__getitem__(a.alerts_sent[0], "status")
        if dropped[0] == 1:
            assert status == "cancelled" and not sends, (status, sends)
        else:
            assert status == "sent" and len(sends) == 1, (status, sends)


def test_concurrent_log_writes_keep_valid_json():
    path = Path(tempfile.mkdtemp()) / "alerts.json"
    a = AlertManager(alarm_seconds=0, log_path=path)
    for i in range(40):
        fall(a, track_id=i, now=0.0)
    for _ in range(150):
        threads = [threading.Thread(target=a._write_log) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        json.loads(path.read_text())


def test_display_status_mapping():
    """What the dashboard shows: never "sent" before the SMS really went out."""
    ds = alert_system.display_status

    def rec(status, dry_run=False, results=()):
        return {"status": status, "dry_run": dry_run, "results": list(results)}
    assert ds(rec("pending")) == "pending"
    assert ds(rec("cancelled")) == "cancelled"
    assert ds(rec("got_up")) == "got_up"
    assert ds(rec("sent")) == "sending"  # thread started, no answer yet
    assert ds(rec("sent", results=[{"to": ["+92"], "status": 201}])) == "sent"
    assert ds(rec("sent", results=[{"to": ["+92"], "status": "error", "code": 401}])) == "failed"
    assert ds(rec("sent", dry_run=True)) == "not_sent"
    assert ds(rec("sent", dry_run=True, results=[{"to": None, "status": "dry_run"}])) == "not_sent"
    assert ds({"time": "t"}) == "sending"  # old record without status/results: treated as sent


def test_send_pending_now_wait_joins_sends_started_by_tick():
    """A send that tick() (or trigger()) already started is also waited for at exit."""
    a = manager(cancel_s=1.0)
    done = []

    def slow(message, record):
        time.sleep(0.3)
        done.append(record)
    a._send_all = slow
    fall(a, now=0.0)
    a.tick(now=5.0)  # starts the send thread
    a.trigger(test=True)
    assert a.send_pending_now(wait_s=5.0) == 0  # nothing pending any more
    assert len(done) == 2, done


def test_pending_alert_written_to_log_at_once():
    """History shows the pending SMS, and a crash in the "I'm OK" window leaves a record."""
    path = Path(tempfile.mkdtemp()) / "alerts.json"
    a = AlertManager(alarm_seconds=0, log_path=path)
    assert fall(a, now=0.0)
    data = json.loads(path.read_text())
    assert [r["status"] for r in data] == ["pending"], data


def test_label_in_sms_text_and_record():
    a = manager(cancel_s=10.0)
    a.update(FallState.FALLING, .9, "x", track_id=7, people_down=[2], now=0.0, label=2)
    rec = a.alerts_sent[-1]
    assert "P2 may have fallen" in rec["message"] and "(P2)" in rec["message"], rec["message"]
    assert rec["track_id"] == 7 and rec["label"] == 2 and rec["people_down"] == [2]
    stand(a, [3.0, 3.5, 4.0, 4.5, 5.0], track_id=7)  # got-up still matches the internal ID
    assert rec["status"] == "got_up", rec["status"]


def test_label_defaults_to_track_id():
    a = manager()
    a.update(FallState.FALLING, .9, "x", track_id=3, now=0.0)
    rec = a.alerts_sent[-1]
    assert rec["label"] == 3 and "P3 may have fallen" in rec["message"]


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)}/{len(tests)} alert tests passed")


if __name__ == "__main__":
    main()
