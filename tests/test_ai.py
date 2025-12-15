import sys
import os
import tempfile

# ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ai.qlearning_agent import QLearningAgent


def test_act_and_observe_updates_q():
    # état simplifié (qr, qc, final_bin, dist_bin, dr_code, dc_code)
    s1 = (0, 0, 0, 3, 1, 1)
    s2 = (1, 0, 0, 3, 1, 1)

    agent = QLearningAgent(n_actions=4, lr=0.5, gamma=0.9, epsilon=0.0)

    # set a known Q value and perform an update
    agent.set_q(s1, 0, 0.0)
    agent.set_q(s2, 0, 0.0)

    # apply an observe with a positive reward
    agent.observe(s1, 0, 10.0, s2, done=False)

    # after update, Q(s1,0) should be > 0
    assert agent.get_q(s1, 0) > 0.0


def test_save_and_load(tmp_path):
    s1 = (0, 0, 0, 3, 1, 1)
    agent = QLearningAgent(n_actions=4, lr=0.5, gamma=0.9, epsilon=0.1)
    agent.set_q(s1, 2, 3.14)

    p = tmp_path / "qtable.pkl"
    agent.save(p)

    loaded = QLearningAgent.load(p)
    assert loaded.get_q(s1, 2) == 3.14
    assert loaded.n_actions == agent.n_actions
