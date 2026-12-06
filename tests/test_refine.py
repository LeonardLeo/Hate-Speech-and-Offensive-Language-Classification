import numpy as np

from refine import decision, choose_rule


def test_decision_weights_change_label():
    probs = [[.4, .5, .1], [.1, .1, .8]]
    assert decision(probs, [2, 1, 1]).tolist() == [0, 2]
    assert decision(probs, [1, 1, 1]).tolist() == [1, 2]


def test_rule_grid():
    labels = [0, 1, 2]
    probs = [[.9,.05,.05], [.05,.9,.05], [.05,.05,.9]]
    rule = choose_rule(labels, probs)
    assert rule["macro_f1"] == 1
    assert rule["hate_precision"] == 1
    assert decision(probs, rule["weights"]).tolist() == labels
