"""Kiểm thử tự động cho thuật toán DQNAgent (PyTorch)."""

import os
import sys
import tempfile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import torch

from agents.dqn_pytorch import DQNAgent, QNetwork, ReplayBuffer
from config import NUM_ACTIONS


def test_dqn_init():
    """Kiểm tra khởi tạo, kiến trúc QNetwork và siêu tham số mặc định."""
    print("-> Kiểm tra khởi tạo DQNAgent và QNetwork...")
    agent = DQNAgent(state_dim=6, seed=42)
    assert agent.lr == 0.001
    assert agent.gamma == 0.95
    assert agent.epsilon == 1.0
    assert agent.epsilon_min == 0.05
    assert agent.epsilon_decay == 0.995
    assert agent.batch_size == 64
    assert agent.target_update_freq == 100
    assert agent.action_space == NUM_ACTIONS == 5

    # Kiểm tra kiến trúc mạng: Input(6) -> Linear(64) -> ReLU -> Linear(64) -> ReLU -> Output(5)
    dummy_input = torch.zeros((4, 6), dtype=torch.float32, device=agent.device)
    out = agent.policy_net(dummy_input)
    assert out.shape == (4, 5), f"Expected shape (4, 5), got {out.shape}"

    # Kiểm tra trọng số ban đầu của policy_net và target_net giống hệt nhau
    for p1, p2 in zip(agent.policy_net.parameters(), agent.target_net.parameters()):
        assert torch.allclose(p1, p2)
    print("   [OK] Khởi tạo, kiến trúc QNetwork và siêu tham số chính xác.")


def test_replay_buffer():
    """Kiểm tra ReplayBuffer push, capacity và sample."""
    print("-> Kiểm tra ReplayBuffer...")
    buf = ReplayBuffer(capacity=5, seed=42)
    for i in range(8):
        s = np.array([i * 0.1, 0.2, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
        s_next = np.array([(i + 1) * 0.1, 0.2, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
        buf.push(s, i % 5, -5.0, s_next, i == 7)

    assert len(buf) == 5, f"Expected capacity 5, got {len(buf)}"

    states, actions, rewards, next_states, terminateds = buf.sample(3)
    assert states.shape == (3, 6) and states.dtype == np.float32
    assert actions.shape == (3,) and actions.dtype == np.int64
    assert rewards.shape == (3,) and rewards.dtype == np.float32
    assert next_states.shape == (3, 6) and next_states.dtype == np.float32
    assert terminateds.shape == (3,) and terminateds.dtype == np.float32
    print("   [OK] ReplayBuffer hoạt động chính xác.")


def test_select_action_eval_mode():
    """Kiểm tra select_action với eval_mode=True."""
    print("-> Kiểm tra select_action (eval_mode=True)...")
    agent = DQNAgent(state_dim=6, seed=42)
    state = np.array([0.2, 0.4, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)

    with torch.no_grad():
        q_vals = agent.policy_net(
            torch.as_tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
        ).squeeze(0).cpu().numpy()
    expected_action = int(np.argmax(q_vals))

    action = agent.select_action(state, eval_mode=True)
    assert 0 <= action < 5
    assert action == expected_action, f"Expected {expected_action}, got {action}"
    print("   [OK] select_action (eval_mode=True) chọn đúng argmax Q(s, a).")


def test_update_and_target_network_sync():
    """Kiểm tra cập nhật trọng số, cờ terminated/truncated và hard update Target Network."""
    print("-> Kiểm tra update() và hard update Target Network...")
    agent = DQNAgent(state_dim=6, batch_size=4, target_update_freq=3, seed=42)

    s = np.array([0.1, 0.2, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    s_next = np.array([0.1, 0.3, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)

    # 3 bước đầu chưa đủ batch_size=4 -> chưa học
    for i in range(3):
        agent.update(s, 1, -5.0, s_next, 0, terminated=False, truncated=False)
    assert agent.learn_step_counter == 0
    assert agent.last_loss is None

    # Bước 4 đủ batch_size=4 -> bắt đầu học (learn_step_counter = 1)
    agent.update(s, 1, -5.0, s_next, 0, terminated=False, truncated=True)
    assert agent.learn_step_counter == 1
    assert agent.last_loss is not None

    # Bước 5 -> learn_step_counter = 2 (chưa sync target_net)
    agent.update(s, 4, 100.0, s_next, 0, terminated=True, truncated=False)
    assert agent.learn_step_counter == 2
    diffs_before_sync = any(
        not torch.allclose(p1, p2)
        for p1, p2 in zip(agent.policy_net.parameters(), agent.target_net.parameters())
    )
    assert diffs_before_sync, "policy_net và target_net phải khác nhau trước khi sync"

    # Bước 6 -> learn_step_counter = 3 == target_update_freq -> hard update target_net
    agent.update(s, 0, -5.0, s_next, 0, terminated=False, truncated=False)
    assert agent.learn_step_counter == 3
    for p1, p2 in zip(agent.policy_net.parameters(), agent.target_net.parameters()):
        assert torch.allclose(p1, p2), "target_net phải đồng bộ với policy_net tại bước thứ 3"
    print("   [OK] update() và hard update Target Network hoạt động chính xác.")


def test_decay_epsilon():
    """Kiểm tra suy giảm epsilon."""
    print("-> Kiểm tra decay_epsilon...")
    agent = DQNAgent(state_dim=6, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.5)
    agent.decay_epsilon()
    assert agent.epsilon == 0.5
    agent.decay_epsilon()
    assert agent.epsilon == 0.25
    agent.decay_epsilon()
    assert agent.epsilon == 0.125
    agent.decay_epsilon()
    assert agent.epsilon == 0.0625
    agent.decay_epsilon()
    assert agent.epsilon == 0.05
    agent.decay_epsilon()
    assert agent.epsilon == 0.05
    print("   [OK] decay_epsilon dừng chính xác tại epsilon_min.")


def test_save_load():
    """Kiểm tra lưu và nạp trọng số .pth."""
    print("-> Kiểm tra save và load (.pth)...")
    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = os.path.join(temp_dir, "test_dqn.pth")
        agent1 = DQNAgent(state_dim=6, seed=42)
        test_state = np.array([0.5, 0.5, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)

        with torch.no_grad():
            q1 = agent1.policy_net(
                torch.as_tensor(test_state, dtype=torch.float32, device=agent1.device).unsqueeze(0)
            ).cpu().numpy()

        agent1.save(model_path)
        assert os.path.exists(model_path)

        agent2 = DQNAgent(state_dim=6, seed=100)
        agent2.load(model_path)
        with torch.no_grad():
            q2 = agent2.policy_net(
                torch.as_tensor(test_state, dtype=torch.float32, device=agent2.device).unsqueeze(0)
            ).cpu().numpy()

        assert np.allclose(q1, q2), "Trọng số nạp lại phải cho đầu ra Q giống hệt"
    print("   [OK] save và load (.pth) hoạt động trơn tru.")


def main():
    print("=" * 60)
    print("KIỂM THỬ ĐƠN VỊ CHO DQN AGENT (PYTORCH)")
    print("=" * 60)
    test_dqn_init()
    test_replay_buffer()
    test_select_action_eval_mode()
    test_update_and_target_network_sync()
    test_decay_epsilon()
    test_save_load()
    print("=" * 60)
    print("TẤT CẢ CÁC BÀI TEST DQN ĐÃ VƯỢT QUA XUẤT SẮC (PASSED)!")
    print("=" * 60)


if __name__ == "__main__":
    main()
