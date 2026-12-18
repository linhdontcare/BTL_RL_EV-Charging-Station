"""Kiểm thử đơn vị tự động cho MonteCarloAgent (On-policy First-visit MC Control)."""

from __future__ import annotations

from collections import defaultdict
import os
import sys
import tempfile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np

from agents.base_agent import BaseAgent
from agents.monte_carlo import MonteCarloAgent
from config import GAMMA, NUM_ACTIONS, REWARD_FAST, REWARD_STEP
from env.ev_charging_env import EVChargingEnv


def test_monte_carlo_init() -> None:
    """Kiểm tra khởi tạo siêu tham số của MonteCarloAgent."""
    print("-> Kiểm tra khởi tạo MonteCarloAgent...")
    agent = MonteCarloAgent()
    assert isinstance(agent, BaseAgent)
    assert agent.action_space == NUM_ACTIONS == 5
    assert agent.gamma == GAMMA == 0.95
    assert agent.epsilon == 0.20
    assert agent.epsilon_min == 0.05
    assert agent.epsilon_decay == 0.998
    assert agent.alpha is None
    assert isinstance(agent.q_table, defaultdict)

    dummy_key = (0, 0, (0, 0, 0, 0))
    assert np.all(agent.q_table[dummy_key] == 0.0)
    assert agent.q_table[dummy_key].shape == (5,)
    print("   [OK] Khởi tạo MonteCarloAgent chuẩn xác.")


def test_epsilon_soft_policy_and_tie_breaking() -> None:
    """Kiểm tra phân phối epsilon-soft pi(a | s) và random tie-breaking."""
    print("-> Kiểm tra chính sách epsilon-soft và tie-breaking...")
    agent = MonteCarloAgent(epsilon=0.20, seed=42)
    state = (2, 4, (0, 1, 1, 1))
    key = MonteCarloAgent.get_state_key(state)

    # 1. Khi tất cả Q = 0 -> random tie-breaking trong eval_mode=True
    actions = [agent.select_action(state, eval_mode=True) for _ in range(50)]
    assert len(set(actions)) > 1, "Cần random tie-breaking khi các Q-value bằng nhau."

    # 2. Khi action 2 là A* duy nhất -> pi(2|s) = 1 - 0.2 + 0.2/5 = 0.84, các action khác = 0.04
    agent.q_table[key][2] = 50.0
    probs = agent.get_action_probs(state)
    expected = np.array([0.04, 0.04, 0.84, 0.04, 0.04])
    assert np.allclose(probs, expected), f"Kỳ vọng {expected}, nhận {probs}"
    assert np.isclose(np.sum(probs), 1.0)

    # eval_mode=True luôn chọn A* = 2
    for _ in range(20):
        assert agent.select_action(state, eval_mode=True) == 2

    # 3. Khi hai hành động có Q max bằng nhau (Action 1 và Action 3) -> tie-breaking
    agent.q_table[key] = np.array([0.0, 80.0, 0.0, 80.0, 0.0])
    tied = {agent.select_action(state, eval_mode=True) for _ in range(60)}
    assert tied == {1, 3}, f"Kỳ vọng tie-breaking giữa {{1, 3}}, nhận {tied}"
    print("   [OK] Phân phối epsilon-soft và tie-breaking đúng chuẩn mã giả.")


def test_first_visit_mc_update_sample_average() -> None:
    """Kiểm tra tính đúng đắn toán học của First-visit MC (sample-average)."""
    print("-> Kiểm tra công thức First-visit MC (sample-average)...")
    agent = MonteCarloAgent(gamma=0.95, alpha=None, seed=42)

    s0 = (1, 1, (0, 0, 1, 1))
    s1 = (1, 2, (0, 0, 1, 1))
    s2 = (1, 3, (0, 0, 1, 1))

    # Episode có lặp lại cặp (s0, 1) ở bước t=0 và t=2:
    # t=0: (s0, a=1, r=-5)
    # t=1: (s1, a=0, r=-5)
    # t=2: (s0, a=1, r=-5)  <- second visit của (s0, 1)
    # t=3: (s2, a=4, r=120), terminated=True
    agent.update(s0, 1, REWARD_STEP, s1, terminated=False, truncated=False)
    agent.update(s1, 0, REWARD_STEP, s0, terminated=False, truncated=False)
    # Trước khi kết thúc episode, Q chưa được cập nhật
    assert np.all(agent.q_table[MonteCarloAgent.get_state_key(s0)] == 0.0)

    agent.update(s0, 1, REWARD_STEP, s2, terminated=False, truncated=False)
    agent.update(s2, 4, REWARD_FAST, s2, terminated=True, truncated=False)

    # Tính tay từ cuối lên đầu:
    # t=3 (s2, 4): G3 = 120.0
    # t=2 (s0, 1): G2 = -5 + 0.95 * 120 = 109.0 (KHÔNG cập nhật vì là lần visit thứ 2 của (s0, 1))
    # t=1 (s1, 0): G1 = -5 + 0.95 * 109 = 98.55
    # t=0 (s0, 1): G0 = -5 + 0.95 * 98.55 = 88.6225 (CẬP NHẬT lần visit đầu tiên)
    k0 = MonteCarloAgent.get_state_key(s0)
    k1 = MonteCarloAgent.get_state_key(s1)
    k2 = MonteCarloAgent.get_state_key(s2)

    assert np.isclose(agent.q_table[k2][4], 120.0)
    assert np.isclose(agent.q_table[k1][0], 98.55)
    assert np.isclose(agent.q_table[k0][1], 88.6225), (
        f"Kỳ vọng first-visit G0=88.6225, nhận {agent.q_table[k0][1]}"
    )
    assert agent.returns_count[k0][1] == 1, "First-visit chỉ được đếm 1 lần cho (s0, 1) trong 1 tập."

    # Episode thứ 2: đi thẳng (s0, 1, -5) -> (s2, 4, 120) kết thúc bằng truncated=True
    agent.update(s0, 1, REWARD_STEP, s2, terminated=False, truncated=False)
    agent.update(s2, 4, REWARD_FAST, s2, terminated=False, truncated=True)
    # Episode 2 cho (s0, 1): G = -5 + 0.95 * 120 = 109.0
    # Trung bình cộng 2 tập cho (s0, 1): (88.6225 + 109.0) / 2 = 98.81125
    assert agent.returns_count[k0][1] == 2
    assert np.isclose(agent.q_table[k0][1], (88.6225 + 109.0) / 2.0)
    print("   [OK] First-visit MC (sample-average) và truncated update chính xác 100%.")


def test_first_visit_mc_constant_alpha() -> None:
    """Kiểm tra tùy chọn cập nhật constant-alpha."""
    print("-> Kiểm tra cập nhật constant-alpha...")
    agent = MonteCarloAgent(gamma=0.95, alpha=0.10, seed=42)
    s0 = (1, 1, (0, 0, 1, 1))
    s1 = (1, 2, (0, 0, 1, 1))

    agent.update(s0, 1, -5.0, s1, terminated=False)
    agent.update(s1, 4, 100.0, s1, terminated=True)
    # G1 = 100 -> Q(s1, 4) = 0.1 * 100 = 10.0
    # G0 = -5 + 0.95 * 100 = 90 -> Q(s0, 1) = 0.1 * 90 = 9.0
    assert np.isclose(agent.q_table[MonteCarloAgent.get_state_key(s1)][4], 10.0)
    assert np.isclose(agent.q_table[MonteCarloAgent.get_state_key(s0)][1], 9.0)
    print("   [OK] Constant-alpha hoạt động chính xác.")


def test_decay_epsilon_and_save_load() -> None:
    """Kiểm tra decay_epsilon và lưu/nạp tệp .npy."""
    print("-> Kiểm tra decay_epsilon và save/load...")
    agent = MonteCarloAgent(epsilon=0.40, epsilon_min=0.05, epsilon_decay=0.5)
    for exp_val in [0.20, 0.10, 0.05, 0.05]:
        agent.decay_epsilon()
        assert np.isclose(agent.epsilon, exp_val)

    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = os.path.join(temp_dir, "monte_carlo_table.npy")
        agent1 = MonteCarloAgent(seed=42)
        key = (4, 5, (0, 0, 1, 1))
        agent1.q_table[key] = np.array([1.0, 2.0, 3.0, 4.0, 120.0])
        agent1.save(model_path)
        assert os.path.isfile(model_path)

        agent2 = MonteCarloAgent(seed=99)
        agent2.load(model_path)
        assert isinstance(agent2.q_table, defaultdict)
        assert np.allclose(agent2.q_table[key], [1.0, 2.0, 3.0, 4.0, 120.0])
        assert np.allclose(agent2.q_table[(8, 1, (1, 1, 1, 1))], np.zeros(5))
    print("   [OK] decay_epsilon và save/load hoạt động chính xác.")


def test_basic_convergence_on_c01() -> None:
    """Kiểm tra hội tụ cơ bản của MonteCarloAgent trên kịch bản C01."""
    print("-> Kiểm tra khả năng hội tụ trên kịch bản C01...")
    env = EVChargingEnv(map_name="default_10x10", obs_type="tuple", render_mode=None)
    agent = MonteCarloAgent(gamma=0.95, epsilon=0.20, epsilon_min=0.05, epsilon_decay=0.995, seed=42)

    for ep in range(1, 501):
        s, _ = env.reset(seed=42 if ep == 1 else None, options={"scenario": "C01"})
        agent.reset_episode()
        terminated = False
        truncated = False
        while not (terminated or truncated):
            a = agent.select_action(s, eval_mode=False)
            s_next, r, terminated, truncated, _ = env.step(a)
            agent.update(s, a, r, s_next, terminated=terminated, truncated=truncated)
            s = s_next
        agent.decay_epsilon()

    # Đánh giá 20 tập greedy
    successes = 0
    for ep in range(1, 21):
        s, info = env.reset(seed=42000 + ep, options={"scenario": "C01"})
        terminated = False
        truncated = False
        while not (terminated or truncated):
            a = agent.select_action(s, eval_mode=True)
            s, _, terminated, truncated, info = env.step(a)
        if info["is_success"]:
            successes += 1

    env.close()
    assert successes == 20, f"Kỳ vọng 20/20 thành công trên C01, nhận {successes}/20"
    print("   [OK] MonteCarloAgent hội tụ 100% (20/20) trên C01.")


def main() -> None:
    print("=" * 65)
    print("KIỂM THỬ ĐƠN VỊ CHO ON-POLICY FIRST-VISIT MONTE CARLO AGENT")
    print("=" * 65)
    test_monte_carlo_init()
    test_epsilon_soft_policy_and_tie_breaking()
    test_first_visit_mc_update_sample_average()
    test_first_visit_mc_constant_alpha()
    test_decay_epsilon_and_save_load()
    test_basic_convergence_on_c01()
    print("=" * 65)
    print("TẤT CẢ CÁC BÀI TEST MONTE CARLO ĐÃ VƯỢT QUA (PASSED)!")
    print("=" * 65)


if __name__ == "__main__":
    main()
