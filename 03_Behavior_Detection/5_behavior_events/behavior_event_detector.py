
from datetime import datetime, timezone


class BehaviorEventDetector:

    def __init__(self):
        self.event_counter = 0
        self.registered_rules = {}
        self.emitted_events = []

        # Initial Experiment 5 rules
        self.register_rule(
            source_type="sustained_looking_away",
            event_type="SUSTAINED_LOOKING_AWAY",
            category="HEAD_DIRECTION",
            severity="LOW",
            description="Student maintained a non-forward head direction."
        )

        self.register_rule(
            source_type="repeated_looking_away",
            event_type="REPEATED_LOOKING_AWAY",
            category="HEAD_DIRECTION",
            severity="MEDIUM",
            description="Student repeatedly looked away within the analysis window."
        )

    def register_rule(
        self,
        source_type,
        event_type,
        category,
        severity,
        description
    ):
        """Register an event type from any behavior component."""

        self.registered_rules[source_type] = {
            "event_type": event_type,
            "category": category,
            "severity": severity,
            "description": description
        }

    def process(
        self,
        source_events,
        source="unknown",
        student_id=None
    ):
        """Convert source events into standardized behavior events."""

        generated_events = []

        for source_event in source_events:

            source_type = source_event.get("type")

            rule = self.registered_rules.get(source_type)

            if rule is None:
                continue

            self.event_counter += 1

            event = {
                "event_id": f"EVT-{self.event_counter:06d}",
                "event_type": rule["event_type"],
                "category": rule["category"],
                "source": source,
                "severity": rule["severity"],
                "description": rule["description"],
                "timestamp": source_event.get("timestamp"),
                "recorded_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "duration": source_event.get("duration"),
                "direction": source_event.get("direction"),
                "student_id": student_id,
                "status": "PENDING_REVIEW",
                "source_data": source_event.copy()
            }

            generated_events.append(event)
            self.emitted_events.append(event)

        return generated_events

    def get_events(self):
        """Return all generated events."""
        return self.emitted_events.copy()

    def reset(self):
        """Clear event history and restart event numbering."""
        self.event_counter = 0
        self.emitted_events.clear()
