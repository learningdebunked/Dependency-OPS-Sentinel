# src/dos_sentinel/core/alerting/alert_manager.py
import hashlib
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any


@dataclass
class Alert:
    id: str
    name: str
    severity: str
    message: str
    timestamp: datetime
    metadata: dict[str, Any]
    fingerprint: str
    status: str = "active"
    acknowledged: bool = False
    silenced_until: datetime | None = None


class AlertManager:
    def __init__(
        self, suppression_window: int = 300, dedupe_window: int = 60  # seconds  # seconds
    ) -> None:
        self.alerts: dict[str, Alert] = {}
        # Alerts are stored by id, which includes the creation time; this index finds the latest
        # alert with a given fingerprint so a repeat inside the dedupe window can be dropped.
        self._latest_by_fingerprint: dict[str, Alert] = {}
        self.suppression_window = suppression_window
        self.dedupe_window = timedelta(seconds=dedupe_window)
        self.suppression_rules: list[dict[str, Any]] = []
        self.notification_channels: dict[str, Callable[[Alert], None]] = {}
        self.logger = logging.getLogger(__name__)

    def add_alert(
        self,
        name: str,
        severity: str,
        message: str,
        metadata: dict[str, Any] | None = None,
        dedupe_key: str | None = None,
    ) -> Alert | None:
        """Add a new alert with deduplication and suppression checks."""
        # Generate fingerprint for deduplication
        fingerprint = self._generate_fingerprint(name, message, metadata, dedupe_key)

        # Check if alert is suppressed
        # Alert names can contain caller-supplied text; escape line breaks before logging
        safe_name = name.replace("\r", "\\r").replace("\n", "\\n")

        if self._is_suppressed(name, metadata):
            self.logger.debug(f"Alert {safe_name} is suppressed")
            return None

        # Check for recent duplicate
        existing = self._latest_by_fingerprint.get(fingerprint)
        if existing is not None:
            if datetime.now() - existing.timestamp < self.dedupe_window:
                self.logger.debug(f"Duplicate alert {safe_name} received, ignoring")
                return None

        # Create new alert. The id must be unique even when two alerts share a clock tick
        # (Windows' clock is coarse), so it doesn't come from the fingerprint and the time.
        alert = Alert(
            id=uuid.uuid4().hex,
            name=name,
            severity=severity,
            message=message,
            timestamp=datetime.now(),
            metadata=metadata or {},
            fingerprint=fingerprint,
        )

        self.alerts[alert.id] = alert
        self._latest_by_fingerprint[fingerprint] = alert
        self._notify(alert)
        return alert

    def _generate_fingerprint(
        self,
        name: str,
        message: str,
        metadata: dict[str, Any] | None,
        dedupe_key: str | None,
    ) -> str:
        """Generate a unique fingerprint for deduplication."""
        if dedupe_key:
            return hashlib.md5(dedupe_key.encode()).hexdigest()

        key_parts = [name, message]
        if metadata:
            key_parts.append(str(sorted(metadata.items())))

        return hashlib.md5("".join(key_parts).encode()).hexdigest()

    def _is_suppressed(self, name: str, metadata: dict[str, Any] | None) -> bool:
        """Check if alert matches any suppression rules."""
        now = datetime.now()

        for rule in self.suppression_rules:
            # Check if rule matches
            if rule["name"] == name and (
                not rule.get("conditions") or self._match_conditions(rule["conditions"], metadata)
            ):

                # Check time window
                if (
                    rule.get("start")
                    and rule.get("end")
                    and not (rule["start"] <= now.time() <= rule["end"])
                ):
                    continue

                # Check if suppression is active
                if rule.get("until") and now > rule["until"]:
                    continue

                return True

        return False

    def add_suppression_rule(
        self,
        name: str,
        conditions: dict[str, Any] | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        until: datetime | None = None,
    ) -> None:
        """Add a new suppression rule."""
        rule = {
            "name": name,
            "conditions": conditions,
            "start": datetime.strptime(start_time, "%H:%M").time() if start_time else None,
            "end": datetime.strptime(end_time, "%H:%M").time() if end_time else None,
            "until": until,
        }
        self.suppression_rules.append(rule)

    def register_notification_channel(self, name: str, callback: Callable[[Alert], None]) -> None:
        """Register a new notification channel."""
        self.notification_channels[name] = callback

    def _notify(self, alert: Alert) -> None:
        """Send notifications through all registered channels."""
        for name, callback in self.notification_channels.items():
            try:
                callback(alert)
                self.logger.debug(f"Notification sent via {name}")
            except Exception as e:
                self.logger.error(f"Failed to send notification via {name}: {e}")

    def ack_alert(self, alert_id: str) -> bool:
        """Acknowledge an alert."""
        if alert_id in self.alerts:
            self.alerts[alert_id].acknowledged = True
            return True
        return False

    def _match_conditions(
        self, conditions: dict[str, Any], metadata: dict[str, Any] | None
    ) -> bool:
        """Check if metadata matches suppression conditions."""
        if not metadata:
            return False

        for key, value in conditions.items():
            if metadata.get(key) != value:
                return False

        return True

    def get_active_alerts(self) -> list[Alert]:
        """Get all active (non-acknowledged) alerts."""
        return [alert for alert in self.alerts.values() if not alert.acknowledged]

    def get_alert(self, alert_id: str) -> Alert | None:
        """Get a specific alert by ID."""
        return self.alerts.get(alert_id)
