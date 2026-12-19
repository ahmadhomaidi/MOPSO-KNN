import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import core


def test_dominates():
    assert core.dominates(np.array([1, 1]), np.array([0, 1]))
    assert not core.dominates(np.array([1, 0]), np.array([0, 1]))
    assert not core.dominates(np.array([1, 1]), np.array([1, 1]))


def test_hypervolume_two_points():
    # points (1, .5) and (.5, 1): union area = .5*1 + .5*.5 = .75
    assert abs(core.hypervolume2d(np.array([[1, .5], [.5, 1]])) - 0.75) < 1e-12


def test_knee_prefers_balanced_point():
    F = np.array([[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]])
    assert core.pick_knee(F) == 1


def test_archive_keeps_only_nondominated():
    P, F = core.update_archive([], [], [np.zeros(2), np.ones(2)], [np.array([.5, .5]), np.array([.6, .6])], 10)
    assert len(F) == 1 and np.allclose(F[0], [.6, .6])


def test_confusion_and_metrics():
    cm = core.confusion(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
    assert cm.tolist() == [[1, 1], [0, 2]]


def test_class_weight_flips_vote():
    # query sits closer to the majority neighbour, but a large minority weight flips the vote
    Xtr = np.array([[0.0], [0.2], [1.0]]); ytr = np.array([0, 0, 1]); Xte = np.array([[0.4]])
    fw = np.ones(1)
    assert core.wknn_predict(Xtr, ytr, Xte, 3, np.array([1.0, 1.0]), fw, 2)[0] == 0
    assert core.wknn_predict(Xtr, ytr, Xte, 3, np.array([1.0, 10.0]), fw, 2)[0] == 1
