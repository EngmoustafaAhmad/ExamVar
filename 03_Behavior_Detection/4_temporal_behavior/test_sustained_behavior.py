
from temporal_analyzer import TemporalBehaviorAnalyzer


def run_test():

    analyzer = TemporalBehaviorAnalyzer(
        sustained_away_threshold=5.0,
        analysis_window=60.0,
        repeated_away_threshold=3
    )

    timeline = [
        (0, "Forward"),
        (2, "Right"),
        (4, "Right"),
        (6, "Right"),
        (8, "Right"),
        (10, "Right"),
        (12, "Forward"),
    ]

    for timestamp, direction in timeline:

        result = analyzer.update(
            direction,
            timestamp=timestamp
        )

        print(
            f"Time: {timestamp}s | "
            f"Direction: {direction} | "
            f"Away: {result['current_away_duration']}s"
        )

        for event in result["events"]:
            print("EVENT:", event)


if __name__ == "__main__":
    run_test()
