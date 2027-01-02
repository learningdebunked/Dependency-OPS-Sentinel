"""AlertManager de-duplication: a repeat inside the dedupe window is dropped, not re-sent."""

from datetime import datetime, timedelta

from dos_sentinel.core.alerting.alert_manager import Alert, AlertManager


def _manager(dedupe_window: int = 60) -> tuple[AlertManager, list[Alert]]:
    manager = AlertManager(dedupe_window=dedupe_window)
    sent: list[Alert] = []
    manager.register_notification_channel("test", sent.append)
    return manager, sent


def test_repeat_with_the_same_dedupe_key_is_dropped():
    manager, sent = _manager()

    first = manager.add_alert("x", "high", "m", dedupe_key="k")
    second = manager.add_alert("x", "high", "other message", dedupe_key="k")

    assert first is not None
    assert second is None
    assert list(manager.alerts.values()) == [first]
    assert sent == [first]


def test_repeat_without_a_dedupe_key_is_dropped():
    manager, sent = _manager()

    first = manager.add_alert("x", "high", "m", metadata={"service": "payments"})
    second = manager.add_alert("x", "high", "m", metadata={"service": "payments"})

    assert first is not None
    assert second is None
    assert sent == [first]


def test_different_alerts_are_all_kept():
    manager, sent = _manager()

    alerts = [
        manager.add_alert("x", "high", "m", dedupe_key="a"),
        manager.add_alert("x", "high", "m", dedupe_key="b"),
        manager.add_alert("y", "high", "m"),
        manager.add_alert("y", "high", "m", metadata={"service": "payments"}),
    ]

    assert None not in alerts
    assert len(manager.alerts) == 4
    assert sent == alerts


def test_repeat_after_the_dedupe_window_is_a_new_alert():
    manager, sent = _manager(dedupe_window=60)

    first = manager.add_alert("x", "high", "m", dedupe_key="k")
    assert first is not None
    first.timestamp -= timedelta(seconds=61)
    second = manager.add_alert("x", "high", "m", dedupe_key="k")

    assert second is not None and second.id != first.id
    assert sent == [first, second]
    # The window now runs from the newer alert.
    assert manager.add_alert("x", "high", "m", dedupe_key="k") is None


def test_suppressed_alert_does_not_start_a_dedupe_window():
    manager, sent = _manager()
    manager.add_suppression_rule("x")

    assert manager.add_alert("x", "high", "m", dedupe_key="k") is None
    manager.suppression_rules.clear()
    alert = manager.add_alert("x", "high", "m", dedupe_key="k")

    assert alert is not None
    assert sent == [alert]


def test_alerts_are_still_found_and_acknowledged_by_id():
    manager, _ = _manager()

    alert = manager.add_alert("x", "high", "m", dedupe_key="k")
    assert alert is not None

    assert manager.get_alert(alert.id) is alert
    assert manager.get_active_alerts() == [alert]
    assert manager.ack_alert(alert.id) is True
    assert manager.get_active_alerts() == []
    assert manager.ack_alert("missing") is False


def test_alerts_in_the_same_clock_tick_get_distinct_ids(monkeypatch):
    frozen = datetime(2026, 1, 1, 12, 0, 0)

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return frozen

    monkeypatch.setattr("dos_sentinel.core.alerting.alert_manager.datetime", FrozenDatetime)
    manager, sent = _manager(dedupe_window=60)

    first = manager.add_alert("x", "high", "m", dedupe_key="k")
    first.timestamp -= timedelta(seconds=61)
    second = manager.add_alert("x", "high", "m", dedupe_key="k")

    assert second is not None and second.id != first.id
    assert len(manager.alerts) == 2
    assert sent == [first, second]
