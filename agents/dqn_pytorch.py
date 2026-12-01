"""Thuật toán Deep Q-Network (DQN) sử dụng PyTorch cho bài toán điều hướng xe điện tìm trạm sạc.

Cài đặt chi tiết:
- Kế thừa lớp BaseAgent.
- QNetwork: Input(2 + k) -> Linear(64) -> ReLU -> Linear(64) -> ReLU -> Output(5).
- ReplayBuffer: Bộ nhớ đệm trải nghiệm với sức chứa tối đa 10.000 mẫu, lấy mẫu ngẫu nhiên theo batch (64).
- Target Network: Cập nhật cứng (hard update) trọng số từ policy_net sang target_net mỗi C = 100 bước học.
- Tối ưu hóa: Adam (lr = 0.001), hàm mất mát MSE.
- Công thức mục tiêu TD:
    y_target = r nếu terminated == True
    y_target = r + gamma * max_{a'} Q_target(s_next, a') nếu ngược lại (kể cả khi truncated == True)
- Hỗ trợ lưu và nạp trọng số mô hình ra/từ định dạng .pth.
"""

from __future__ import annotations

from collections import deque
import os
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.base_agent import BaseAgent
from config import NUM_ACTIONS


class QNetwork(nn.Module):
    """Mạng nơ-ron xấp xỉ hàm Q(s, a) cho DQN."""

    def __init__(self, state_dim: int, action_space: int = NUM_ACTIONS) -> None:
        """Khởi tạo kiến trúc mạng MLP.

        Tham số:
            state_dim: Số chiều vector trạng thái đầu vào (2 + k).
            action_space: Số lượng hành động rời rạc đầu ra (mặc định 5).
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_space),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lan truyền thuận qua mạng Q."""
        return self.net(x)


class ReplayBuffer:
    """Bộ nhớ đệm trải nghiệm (Experience Replay Buffer) cho DQN."""

    def __init__(self, capacity: int = 10000, seed: Optional[int] = None) -> None:
        """Khởi tạo ReplayBuffer.

        Tham số:
            capacity: Sức chứa tối đa của buffer (mặc định 10.000).
            seed: Hạt giống ngẫu nhiên cho việc lấy mẫu batch.
        """
        self.buffer: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacity)
        self.rng: np.random.Generator = np.random.default_rng(seed)

    def push(
        self,
        state: Any,
        action: int,
        reward: float,
        next_state: Any,
        terminated: bool,
    ) -> None:
        """Lưu một mẫu chuyển tiếp (s, a, r, s_next, terminated) vào buffer."""
        s_arr = np.asarray(state, dtype=np.float32)
        s_next_arr = np.asarray(next_state, dtype=np.float32)
        self.buffer.append((s_arr, int(action), float(reward), s_next_arr, bool(terminated)))

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Lấy mẫu ngẫu nhiên một batch từ buffer."""
        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
        states, actions, rewards, next_states, terminateds = zip(
            *(self.buffer[idx] for idx in indices)
        )
        return (
            np.stack(states).astype(np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.stack(next_states).astype(np.float32),
            np.array(terminateds, dtype=np.float32),
        )

    def __len__(self) -> int:
        """Trả về số lượng mẫu hiện có trong buffer."""
        return len(self.buffer)


class DQNAgent(BaseAgent):
    """Tác tử Deep Q-Network (DQN) sử dụng PyTorch."""

    def __init__(
        self,
        state_dim: int = 6,
        action_space: int = NUM_ACTIONS,
        lr: float = 0.001,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
        buffer_capacity: int = 10000,
        batch_size: int = 128,
        target_update_freq: int = 100,
        seed: Optional[int] = None,
        device: Optional[str] = None,
    ) -> None:
        """Khởi tạo tác tử DQN.

        Tham số:
            state_dim: Số chiều vector trạng thái (mặc định 6 cho bản đồ 4 trụ sạc).
            action_space: Số lượng hành động rời rạc (mặc định 5).
            lr: Tốc độ học cho Adam optimizer (mặc định 0.001).
            gamma: Hệ số chiết khấu (mặc định 0.95).
            epsilon: Tỷ lệ khám phá ban đầu (mặc định 1.0).
            epsilon_min: Tỷ lệ khám phá tối thiểu (mặc định 0.05).
            epsilon_decay: Hệ số suy giảm epsilon mỗi episode (mặc định 0.995).
            buffer_capacity: Sức chứa tối đa của Replay Buffer (mặc định 10.000).
            batch_size: Kích thước batch huấn luyện (mặc định 64).
            target_update_freq: Tần suất cập nhật cứng target network (mặc định 100 bước).
            seed: Hạt giống ngẫu nhiên phục vụ tái lập thực nghiệm.
            device: Thiết bị tính toán ('cpu' hoặc 'cuda').
        """
        super().__init__()
        self.state_dim: int = int(state_dim)
        self.action_space: int = int(action_space)
        self.lr: float = float(lr)
        self.gamma: float = float(gamma)
        self.epsilon: float = float(epsilon)
        self.epsilon_min: float = float(epsilon_min)
        self.epsilon_decay: float = float(epsilon_decay)
        self.batch_size: int = int(batch_size)
        self.target_update_freq: int = int(target_update_freq)

        self.rng: np.random.Generator = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)

        if device is None:
            self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Khởi tạo Policy Network và Target Network
        self.policy_net: QNetwork = QNetwork(self.state_dim, self.action_space).to(self.device)
        self.target_net: QNetwork = QNetwork(self.state_dim, self.action_space).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Tối ưu hóa Adam và hàm mất mát MSE
        self.optimizer: optim.Adam = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.loss_fn: nn.MSELoss = nn.MSELoss()

        # Replay Buffer và bộ đếm bước học
        self.replay_buffer: ReplayBuffer = ReplayBuffer(capacity=buffer_capacity, seed=seed)
        self.learn_step_counter: int = 0
        self.last_loss: Optional[float] = None

    def select_action(self, state: Any, eval_mode: bool = False) -> int:
        """Chọn hành động theo chiến lược epsilon-greedy hoặc tham lam khi đánh giá."""
        if not eval_mode and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.action_space))

        state_arr = np.asarray(state, dtype=np.float32)
        state_t = torch.as_tensor(state_arr, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_net(state_t).squeeze(0).cpu().numpy()

        max_q = np.max(q_values)
        best_actions = np.flatnonzero(np.isclose(q_values, max_q, atol=1e-8))
        if len(best_actions) == 1:
            return int(best_actions[0])
        return int(self.rng.choice(best_actions))

    def update(
        self,
        s: Any,
        a: int,
        r: float,
        s_next: Any,
        a_next: int,
        terminated: bool,
        truncated: bool = False,
    ) -> None:
        """Lưu trải nghiệm vào Replay Buffer và cập nhật mạng Q theo mini-batch.

        Lưu ý:
            - Tham số `a_next` và `truncated` được giữ để tương thích giao diện BaseAgent.
            - Chỉ cờ `terminated` được dùng để ngắt bootstrap trong công thức TD Target;
              nếu `truncated == True`, giá trị bootstrap vẫn được giữ nguyên.
        """
        self.replay_buffer.push(s, a, r, s_next, terminated)

        if len(self.replay_buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, terminateds = self.replay_buffer.sample(self.batch_size)

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        terminateds_t = torch.as_tensor(terminateds, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Q(s, a) hiện tại từ policy_net: shape (batch_size, 1)
        q_values = self.policy_net(states_t).gather(1, actions_t)

        # Tính TD Target từ target_net với torch.no_grad()
        with torch.no_grad():
            next_q_values = self.target_net(next_states_t).max(dim=1, keepdim=True)[0]
            y_target = rewards_t + (1.0 - terminateds_t) * self.gamma * next_q_values

        loss = self.loss_fn(q_values, y_target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.last_loss = float(loss.item())
        self.learn_step_counter += 1

        # Hard update Target Network mỗi C = target_update_freq bước học
        if self.learn_step_counter % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self) -> None:
        """Giảm epsilon theo hệ số epsilon_decay cho đến khi chạm epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str) -> None:
        """Lưu trọng số mạng Q ra tệp .pth."""
        abs_path = os.path.abspath(path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        checkpoint = {
            "policy_net_state_dict": self.policy_net.state_dict(),
            "target_net_state_dict": self.target_net.state_dict(),
            "state_dim": self.state_dim,
            "action_space": self.action_space,
        }
        torch.save(checkpoint, abs_path)

    def load(self, path: str) -> None:
        """Nạp trọng số mạng Q từ tệp .pth."""
        abs_path = os.path.abspath(path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"Không tìm thấy tệp mô hình tại: {abs_path}")

        checkpoint = torch.load(abs_path, map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_net_state_dict"])
        self.target_net.eval()
