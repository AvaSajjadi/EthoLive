"""The counterexample in the paper: inverse-frequency weighted accuracy and F1 can rank two policies oppositely."""

from fractions import Fraction as F

PI = F(1, 100)                                   # share of the rare class


def scores(tpr, fpr, pi=PI):
    tp, fn = pi * tpr, pi * (1 - tpr)
    fp, tn = (1 - pi) * fpr, (1 - pi) * (1 - fpr)
    weighted = (tp / pi + tn / (1 - pi)) / 2      # inverse-frequency weights = balanced accuracy
    return weighted, 2 * tp / (2 * tp + fp + fn), 2 * tn / (2 * tn + fp + fn)


def test_rankings_disagree():
    a, b = scores(F(1, 2), F(0)), scores(F(9, 10), F(1, 10))
    assert (a[0], b[0]) == (F(3, 4), F(9, 10)) and b[0] > a[0]
    assert a[1] == F(2, 3) and a[1] > b[1]
    assert b[1] == F(18, 118)                     # 0.1525
    assert (a[1] + a[2]) / 2 > (b[1] + b[2]) / 2  # also when the background class is averaged in


def test_values_quoted_in_the_paper():
    a, b = scores(F(1, 2), F(0)), scores(F(9, 10), F(1, 10))
    assert round(float(b[1]), 4) == 0.1525
    assert round(float((a[1] + a[2]) / 2), 3) == 0.832
    assert round(float((b[1] + b[2]) / 2), 3) == 0.550


def test_marginal_value_of_one_more_emission():
    """phi' - phi = (2 dTP - phi dP) / D' for any change in true positives and predicted positives."""
    tp, pred, actual = F(30), F(50), F(40)
    phi = 2 * tp / (pred + actual)
    for d_tp, d_pred in ((1, 1), (0, 1), (-1, -1), (0, -1)):
        new = 2 * (tp + d_tp) / (pred + d_pred + actual)
        assert new - phi == (2 * d_tp - phi * d_pred) / (pred + d_pred + actual)
