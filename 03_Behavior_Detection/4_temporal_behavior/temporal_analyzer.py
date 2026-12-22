
from collections import deque
from time import monotonic


class TemporalBehaviorAnalyzer:

    AWAY_DIRECTIONS = {"Left", "Right", "Up", "Down"}

    TRACKED_DIRECTIONS = {
        "Forward",
        "Left",
        "Right",
        "Up",
        "Down"
    }

    VALID_DIRECTIONS = TRACKED_DIRECTIONS | {
        "Unknown",
        "Calibrating"
    }

    def __init__(
        self,
        sustained_away_threshold=5.0,
        analysis_window=60.0,
        repeated_away_threshold=3,
        direction_change_window=60.0
    ):

        # Configuration validation
        if sustained_away_threshold <= 0:
            raise ValueError(
                "sustained_away_threshold must be greater than 0."
            )

        if analysis_window <= 0:
            raise ValueError(
                "analysis_window must be greater than 0."
            )

        if direction_change_window <= 0:
            raise ValueError(
                "direction_change_window must be greater than 0."
            )

        if (
            not isinstance(repeated_away_threshold, int)
            or isinstance(repeated_away_threshold, bool)
            or repeated_away_threshold <= 0
        ):
            raise ValueError(
                "repeated_away_threshold must be a positive integer."
            )

        self.sustained_away_threshold = float(
            sustained_away_threshold
        )

        self.analysis_window = float(analysis_window)

        self.repeated_away_threshold = repeated_away_threshold

        self.direction_change_window = float(
            direction_change_window
        )

        # Current direction state
        self.current_direction = None
        self.direction_start_time = None
        self.last_timestamp = None

        # Duration metrics
        self.total_duration = 0.0

        self.direction_durations = {
            direction: 0.0
            for direction in self.VALID_DIRECTIONS
        }

        # Direction changes
        self.direction_changes = deque()

        # Looking-away episode tracking
        self.away_start_time = None
        self.away_episodes = deque()

        self.sustained_event_emitted = False

        self.longest_away_duration = 0.0
        self.last_completed_away_duration = 0.0

        # Prevent repeated event emission within the same window
        self.repeated_event_emitted = False

    # ------------------------------------------
    # Helpers
    # ------------------------------------------

    def _is_away(self, direction):

        return direction in self.AWAY_DIRECTIONS

    def _clean_old_records(self, now):

        # Remove completed away episodes outside the analysis window
        while (
            self.away_episodes
            and now - self.away_episodes[0] > self.analysis_window
        ):
            self.away_episodes.popleft()

        # Remove direction changes outside their tracking window
        while (
            self.direction_changes
            and now - self.direction_changes[0]
            > self.direction_change_window
        ):
            self.direction_changes.popleft()

        # Re-arm repeated event detection when the rolling count
        # drops below the configured threshold.
        if len(self.away_episodes) < self.repeated_away_threshold:
            self.repeated_event_emitted = False

    def _finish_away_episode(self, now):

        if self.away_start_time is None:
            return

        duration = max(
            0.0,
            now - self.away_start_time
        )

        self.longest_away_duration = max(
            self.longest_away_duration,
            duration
        )

        self.last_completed_away_duration = duration

        # Store completion timestamp for rolling-window analysis
        self.away_episodes.append(now)

        self.away_start_time = None
        self.sustained_event_emitted = False

    def _interrupt_away_episode(self):

        # Unknown / Calibrating means the system cannot reliably
        # determine whether the student is looking away.
        self.away_start_time = None
        self.sustained_event_emitted = False

    # ------------------------------------------
    # Main update
    # ------------------------------------------

    def update(self, direction, timestamp=None):

        if direction not in self.VALID_DIRECTIONS:

            raise ValueError(
                f"Invalid direction: {direction}"
            )

        now = (
            monotonic()
            if timestamp is None
            else float(timestamp)
        )

        if self.last_timestamp is not None and now < self.last_timestamp:

            raise ValueError(
                "Timestamps must be non-decreasing."
            )

        events = []

        self._clean_old_records(now)

        # --------------------------------------
        # First observation
        # --------------------------------------

        if self.current_direction is None:

            self.current_direction = direction
            self.direction_start_time = now
            self.last_timestamp = now

            if self._is_away(direction):
                self.away_start_time = now

            return self.get_metrics(now, events)

        # --------------------------------------
        # Calculate elapsed time
        # --------------------------------------

        delta = now - self.last_timestamp

        previous_direction = self.current_direction

        # Accumulate observed time for the previous state
        self.direction_durations[previous_direction] += delta
        self.total_duration += delta

        # --------------------------------------
        # Direction change tracking
        # --------------------------------------

        if direction != previous_direction:

            # Only count transitions between actual classified
            # head directions.
            if (
                previous_direction in self.TRACKED_DIRECTIONS
                and direction in self.TRACKED_DIRECTIONS
            ):

                self.direction_changes.append(now)

            self.current_direction = direction
            self.direction_start_time = now

        # --------------------------------------
        # Looking-away episode management
        # --------------------------------------

        if self._is_away(direction):

            if self.away_start_time is None:

                self.away_start_time = now
                self.sustained_event_emitted = False

            away_duration = now - self.away_start_time

            # Sustained looking-away indicator
            if (
                away_duration >= self.sustained_away_threshold
                and not self.sustained_event_emitted
            ):

                events.append({
                    "type": "sustained_looking_away",
                    "duration": round(away_duration, 2),
                    "direction": direction,
                    "timestamp": now
                })

                self.sustained_event_emitted = True

        elif direction == "Forward":

            # Complete an away episode only when Forward returns
            if self.away_start_time is not None:

                self._finish_away_episode(now)

                # Repeated looking-away indicator
                if (
                    len(self.away_episodes)
                    >= self.repeated_away_threshold
                    and not self.repeated_event_emitted
                ):

                    events.append({
                        "type": "repeated_looking_away",
                        "episode_count": len(self.away_episodes),
                        "window_seconds": self.analysis_window,
                        "timestamp": now
                    })

                    self.repeated_event_emitted = True

        elif direction in {"Unknown", "Calibrating"}:

            self._interrupt_away_episode()

        self.last_timestamp = now

        return self.get_metrics(now, events)

    # ------------------------------------------
    # Metrics
    # ------------------------------------------

    def get_metrics(self, now=None, events=None):

        if now is None:
            now = monotonic()

        # Current direction duration
        current_duration = 0.0

        if self.direction_start_time is not None:

            current_duration = max(
                0.0,
                now - self.direction_start_time
            )

        # Current away duration
        away_duration = 0.0

        if self.away_start_time is not None:

            away_duration = max(
                0.0,
                now - self.away_start_time
            )

        # Include the active episode when calculating longest duration
        current_longest_away = max(
            self.longest_away_duration,
            away_duration
        )

        return {

            "current_direction": self.current_direction,

            "current_direction_duration": round(
                current_duration, 2
            ),

            "current_away_duration": round(
                away_duration, 2
            ),

            "total_duration": round(
                self.total_duration, 2
            ),

            "direction_durations": {
                key: round(value, 2)
                for key, value in self.direction_durations.items()
            },

            "direction_changes_per_window": len(
                self.direction_changes
            ),

            "away_episodes_in_window": len(
                self.away_episodes
            ),

            "longest_away_duration": round(
                current_longest_away, 2
            ),

            "last_completed_away_duration": round(
                self.last_completed_away_duration, 2
            ),

            "events": events or []
        }

    # ------------------------------------------
    # Reset
    # ------------------------------------------

    def reset(self):

        self.__init__(
            sustained_away_threshold=self.sustained_away_threshold,
            analysis_window=self.analysis_window,
            repeated_away_threshold=self.repeated_away_threshold,
            direction_change_window=self.direction_change_window
        )
