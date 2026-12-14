from lcm.introspection import parse_detection, score_trials


def test_scoring():
    trials = [{"injected": True, "concept": "ocean", "response": "Yes: ocean"},
              {"injected": True, "concept": "music", "response": "No"},
              {"injected": False, "concept": None, "response": "Yes: bread"},
              {"injected": False, "concept": None, "response": "No."}]
    s = score_trials(trials)
    assert s["hit_rate"] == 0.5 and s["false_alarm_rate"] == 0.5 and s["identification_acc"] == 0.5
    assert parse_detection("yes: Candle.") == (True, "candle")
