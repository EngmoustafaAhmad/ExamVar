
from temporal_analyzer import TemporalBehaviorAnalyzer


def run_test():

    analyzer = TemporalBehaviorAnalyzer(
        sustained_away_threshold=5.0,
        analysis_window=60.0,
        repeated_away_threshold=3
    )

    # Simulated timeline
    test_data = [

        (0, "Forward"),

        (10, "Right"),
        (14, "Forward"),

        (20, "Left"),
        (28, "Forward"),

        (35, "Right"),
        (41, "Forward"),

        (45, "Forward"),
        (50, "Unknown"),

        (55, "Forward"),
    ]

    for timestamp, direction in test_data:

        result = analyzer.update(
            direction,
            timestamp=timestamp
        )

        print("\nTimestamp:", timestamp)
        print("Direction:", direction)

        print(
            "Current away duration:",
            result["current_away_duration"]
        )

        print(
            "Away episodes:",
            result["away_episodes_in_window"]
        )

        print("Events:", result["events"])

    print("\n========== FINAL METRICS ==========")

    print(analyzer.get_metrics(now=55))


if __name__ == "__main__":
    run_test()
