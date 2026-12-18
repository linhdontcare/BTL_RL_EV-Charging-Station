"""Thuật toán On-policy First-visit Monte Carlo Control (for epsilon-soft policies).

Cài đặt bám sát mã giả chuẩn Sutton & Barto (Chương 5) và giao diện BaseAgent:
- Kế thừa lớp BaseAgent.
- Quản lý Q-table dạng defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64)).
- Lưu số lần xuất hiện lần đầu N(s, a) để tính trung bình cộng incremental
  Q(s, a) <- average(Returns(s, a)) (hoặc hỗ trợ tùy chọn constant-alpha).
- Khóa trạng thái tuple hashable: (x, y, tuple(station_status)) khớp với EVChargingEnv.
- Chính sách epsilon-soft:
      pi(a | s) = 1 - epsilon + epsilon / |A|  nếu a = argmax_a Q(s, a)
      pi(a | s) = epsilon / |A|                nếu ngược lại
  (tương đương hoàn toàn với epsilon-greedy kèm random tie-breaking).
- Cập nhật cuối mỗi episode (khi terminated hoặc truncated):
  Duyệt ngược từ t = T - 1 về 0:
      G <- gamma * G + R_{t+1}
      Nếu (S_t, A_t) chưa từng xuất hiện trước t trong episode (First-visit):
          Cập nhật Q(S_t, A_t) theo Returns(S_t, A_t).
- Lưu và nạp Q-table dưới định dạng .npy tương thích toàn bộ hệ thống.
"""

from __future__ import annotations

from collections import defaultdict
import os
from typing import Any, Optional

import numpy as np

from agents.base_agent import BaseAgent
from config import GAMMA, NUM_ACTIONS


class MonteCarloAgent(BaseAgent):
    """Tác tử On-policy First-visit Monte Carlo Control (cho chính sách epsilon-soft)."""

    def __init__(
        self,
        action_space: int = NUM_ACTIONS,
        gamma: float = GAMMA,
        epsilon: float = 0.20,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.998,
        alpha: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Khởi tạo tác tử On-policy First-visit MC Control.

        Tham số:
            action_space: Số lượng hành động rời rạc (mặc định 5).
            gamma: Hệ số chiết khấu (discount factor), mặc định 0.95.
            epsilon: Tham số thăm dò của chính sách epsilon-soft (mặc định 0.20).
            epsilon_min: Ngưỡng epsilon tối thiểu (mặc định 0.05).
            epsilon_decay: Hệ số suy giảm epsilon sau mỗi episode (mặc định 0.998;
                           đặt 1.0 nếu muốn giữ epsilon cố định như mã giả gốc).
            alpha: Nếu None (mặc định), cập nhật theo trung bình cộng sample-average
                   đúng mã giả Q(s, a) <- average(Returns(s, a)).
                   Nếu truyền giá trị thực (ví dụ 0.10), dùng cập nhật constant-alpha.
            seed: Hạt giống ngẫu nhiên phục vụ tái lập thực nghiệm.
        """
        super().__init__()
        self.action_space: int = int(action_space)
        self.gamma: float = float(gamma)
        self.epsilon: float = float(epsilon)
        self.epsilon_min: float = float(epsilon_min)
        self.epsilon_decay: float = float(epsilon_decay)
        self.alpha: Optional[float] = float(alpha) if alpha is not None else None

        # Bộ sinh số ngẫu nhiên riêng cho tác tử để đảm bảo tái lập khoa học
        self.rng: np.random.Generator = np.random.default_rng(seed)

        # Bảng Q-table động chỉ cấp phát cho các trạng thái thực tế xuất hiện
        self.q_table: defaultdict[tuple[int, int, tuple[int, ...]], np.ndarray] = defaultdict(
            lambda: np.zeros(self.action_space, dtype=np.float64)
        )

        # Bộ đếm số lần first-visit N(s, a) để tính trung bình cộng Returns(s, a)
        self.returns_count: defaultdict[tuple[int, int, tuple[int, ...]], np.ndarray] = defaultdict(
            lambda: np.zeros(self.action_space, dtype=np.int64)
        )

        # Bộ đệm lưu quỹ đạo (s_t, a_t, r_{t+1}) trong 1 episode
        self.episode_trajectory: list[tuple[tuple[int, int, tuple[int, ...]], int, float]] = []

    @staticmethod
    def get_state_key(state: Any) -> tuple[int, int, tuple[int, ...]]:
        """Chuyển đổi quan sát từ môi trường sang khóa tuple hashable chuẩn.

        Khóa có dạng: (x, y, tuple(station_status)) đồng bộ với EVChargingEnv.
        """
        if isinstance(state, tuple) and len(state) == 3 and isinstance(state[2], tuple):
            return (int(state[0]), int(state[1]), tuple(int(c) for c in state[2]))

        if isinstance(state, (tuple, list)):
            if len(state) == 3:
                return (int(state[0]), int(state[1]), tuple(int(c) for c in state[2]))
            if len(state) > 3:
                return (int(state[0]), int(state[1]), tuple(int(c) for c in state[2:]))

        if isinstance(state, np.ndarray):
            flat = state.ravel()
            return (int(flat[0]), int(flat[1]), tuple(int(c) for c in flat[2:]))

        raise TypeError(f"Không thể chuyển đổi trạng thái '{state}' sang khóa Q-table.")

    def _greedy_action(self, q_values: np.ndarray) -> int:
        """Chọn A* = argmax_a Q(s, a) với phá vỡ hòa ngẫu nhiên (random tie-breaking)."""
        max_q = np.max(q_values)
        best_actions = np.flatnonzero(np.isclose(q_values, max_q, atol=1e-8))
        if len(best_actions) == 1:
            return int(best_actions[0])
        return int(self.rng.choice(best_actions))

    def get_action_probs(self, state: Any) -> np.ndarray:
        """Tính phân phối xác suất chính sách epsilon-soft pi(a | s) theo mã giả:

            pi(a | s) = 1 - epsilon + epsilon / |A|   nếu a = A*
            pi(a | s) = epsilon / |A|                 nếu a != A*
        """
        key = self.get_state_key(state)
        q_values = self.q_table[key]
        best_action = self._greedy_action(q_values)

        probs = np.full(
            self.action_space,
            self.epsilon / self.action_space,
            dtype=np.float64,
        )
        probs[best_action] += 1.0 - self.epsilon
        return probs

    def select_action(self, state: Any, eval_mode: bool = False) -> int:
        """Chọn hành động theo chính sách epsilon-soft khi train hoặc tham lam khi eval.

        Tham số:
            state: Trạng thái hiện tại từ môi trường.
            eval_mode:
                - False: Lấy mẫu theo phân phối epsilon-soft pi(a | s).
                - True: Khai thác tham lam tuyệt đối argmax_a Q(s, a) với random tie-breaking.
        """
        key = self.get_state_key(state)
        q_values = self.q_table[key]

        if eval_mode:
            return self._greedy_action(q_values)

        probs = self.get_action_probs(key)
        return int(self.rng.choice(self.action_space, p=probs))

    def reset_episode(self) -> None:
        """Xóa bộ đệm quỹ đạo episode hiện tại."""
        self.episode_trajectory.clear()

    def _update_from_episode(self) -> None:
        """Thực hiện cập nhật On-policy First-visit MC Control khi kết thúc episode."""
        if not self.episode_trajectory:
            return

        # Xác định chỉ số xuất hiện đầu tiên (first-visit) của mỗi cặp (s, a)
        first_visit_idx: dict[tuple[tuple[int, int, tuple[int, ...]], int], int] = {}
        for idx, (s_key, a, _) in enumerate(self.episode_trajectory):
            pair = (s_key, a)
            if pair not in first_visit_idx:
                first_visit_idx[pair] = idx

        # Duyệt ngược t = T - 1, T - 2, ..., 0: G <- gamma * G + R_{t+1}
        g_return = 0.0
        for t in range(len(self.episode_trajectory) - 1, -1, -1):
            s_key, a, reward = self.episode_trajectory[t]
            g_return = reward + self.gamma * g_return

            # Chỉ cập nhật nếu (S_t, A_t) không xuất hiện trong S_0..S_{t-1}
            if t == first_visit_idx[(s_key, a)]:
                if self.alpha is None:
                    self.returns_count[s_key][a] += 1
                    n_visits = self.returns_count[s_key][a]
                    self.q_table[s_key][a] += (g_return - self.q_table[s_key][a]) / n_visits
                else:
                    self.q_table[s_key][a] += self.alpha * (g_return - self.q_table[s_key][a])

        self.episode_trajectory.clear()

    def update(
        self,
        s: Any,
        a: int,
        r: float,
        s_next: Any,
        a_next: Optional[int] = None,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """Ghi nhận bước chuyển tiếp (s, a, r); cập nhật Q-table khi kết thúc episode.

        Lưu ý:
            Monte Carlo học từ toàn bộ episode hoàn chỉnh nên chỉ cập nhật Q-table
            tại bước cuối khi `terminated == True` hoặc `truncated == True`.
        """
        del s_next, a_next  # Monte Carlo không bootstrap từ trạng thái kế tiếp

        s_key = self.get_state_key(s)
        self.episode_trajectory.append((s_key, int(a), float(r)))

        if terminated or truncated:
            self._update_from_episode()

    def decay_epsilon(self) -> None:
        """Giảm tham số epsilon của chính sách epsilon-soft sau mỗi episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str) -> None:
        """Lưu Q-table dạng dict(self.q_table) ra tệp .npy."""
        abs_path = os.path.abspath(path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        q_dict = dict(self.q_table)
        np.save(abs_path, q_dict)

    def load(self, path: str) -> None:
        """Nạp Q-table từ tệp .npy vào lại defaultdict."""
        abs_path = os.path.abspath(path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"Không tìm thấy tệp mô hình tại: {abs_path}")

        loaded_data = np.load(abs_path, allow_pickle=True).item()
        if not isinstance(loaded_data, dict):
            raise ValueError(
                f"Dữ liệu trong {abs_path} không hợp lệ (cần dict, nhận {type(loaded_data)})."
            )

        self.q_table = defaultdict(
            lambda: np.zeros(self.action_space, dtype=np.float64),
            loaded_data,
        )
        self.returns_count = defaultdict(
            lambda: np.zeros(self.action_space, dtype=np.int64)
        )
        self.episode_trajectory.clear()
