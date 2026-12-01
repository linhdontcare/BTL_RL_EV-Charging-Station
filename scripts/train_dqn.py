"""Script huấn luyện và đánh giá thuật toán DQN (PyTorch) cho bài toán EV Charging Station.

Tính năng:
- Khởi tạo môi trường EVChargingEnv với obs_type="box" (vector chuẩn hóa [x/(N-1), y/(M-1), c1, ..., ck]).
- Huấn luyện tác tử DQNAgent với Experience Replay Buffer và Target Network.
- Hỗ trợ chạy theo seed đơn lẻ (mặc định 42) hoặc bộ 5 seeds chuẩn [42, 100, 2026, 7, 99].
- Hỗ trợ chọn kịch bản bất kỳ từ C01 đến C08.
- Ghi log đầy đủ các chỉ số: tổng reward, số bước, collision_attempts, is_success, loss,
  thời gian huấn luyện (time.perf_counter()).
- Tự động chạy đánh giá 100 episodes với eval_mode=True sau khi huấn luyện xong.
- Lưu trọng số mạng Q ra tệp .pth và lưu lịch sử huấn luyện ra tệp .csv trong thư mục logs/.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Any

# Đảm bảo import được module từ thư mục gốc
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np

from agents.dqn_pytorch import DQNAgent
import config
from env.ev_charging_env import EVChargingEnv


def parse_args() -> argparse.Namespace:
    """Xử lý các đối số dòng lệnh."""
    parser = argparse.ArgumentParser(
        description="Huấn luyện và đánh giá thuật toán DQN trên môi trường EVChargingEnv."
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="C01",
        choices=[f"C0{i}" for i in range(1, 9)],
        help="Kịch bản huấn luyện và đánh giá (C01 đến C08, mặc định: C01).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed ngẫu nhiên cho một lần chạy (mặc định: 42).",
    )
    parser.add_argument(
        "--all-seeds",
        action="store_true",
        help="Chạy tuần tự trên toàn bộ 5 seeds chuẩn [42, 100, 2026, 7, 99] và tổng hợp thống kê.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3000,
        help="Số episodes huấn luyện (mặc định: 3000).",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=100,
        help="Số episodes đánh giá sau huấn luyện (mặc định: 100).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Tốc độ học Adam lr (mặc định: 0.001).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.95,
        help="Hệ số chiết khấu gamma (mặc định: 0.95).",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1.0,
        help="Epsilon ban đầu (mặc định: 1.0).",
    )
    parser.add_argument(
        "--epsilon-min",
        type=float,
        default=0.05,
        help="Epsilon tối thiểu (mặc định: 0.05).",
    )
    parser.add_argument(
        "--epsilon-decay",
        type=float,
        default=0.999,
        help="Hệ số suy giảm epsilon (mặc định: 0.995).",
    )
    parser.add_argument(
        "--buffer-capacity",
        type=int,
        default=10000,
        help="Sức chứa tối đa của Replay Buffer (mặc định: 10000).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Kích thước mini-batch (mặc định: 64).",
    )
    parser.add_argument(
        "--target-update",
        type=int,
        default=100,
        help="Tần suất cập nhật cứng Target Network (mặc định: 100 bước).",
    )
    parser.add_argument(
        "--map",
        type=str,
        default="default_10x10",
        choices=list(config.MAP_CONFIGS.keys()),
        help="Bản đồ mô phỏng ('default_10x10' hoặc 'extended_15x15').",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="Khoảng cách episode in log tiến độ huấn luyện (mặc định: 100).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="models",
        help="Thư mục lưu trữ trọng số .pth (mặc định: models).",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Thư mục lưu trữ tệp log CSV (mặc định: logs).",
    )
    return parser.parse_args()


def train_dqn(
    env: EVChargingEnv,
    agent: DQNAgent,
    episodes: int,
    scenario_id: str,
    seed: int,
    log_interval: int = 100,
) -> tuple[list[dict[str, Any]], float]:
    """Thực thi vòng lặp huấn luyện DQN."""
    history: list[dict[str, Any]] = []
    print(f"\n--- BẮT ĐẦU HUẤN LUYỆN DQN | Scenario: {scenario_id} | Seed: {seed} | Episodes: {episodes} ---")

    start_time = time.perf_counter()

    for ep in range(1, episodes + 1):
        if ep == 1:
            s, info = env.reset(seed=seed, options={"scenario": scenario_id})
        else:
            s, info = env.reset(options={"scenario": scenario_id})

        episode_reward = 0.0
        episode_losses: list[float] = []
        done = False

        while not done:
            a = agent.select_action(s, eval_mode=False)
            s_next, r, terminated, truncated, info = env.step(a)
            episode_reward += r

            agent.update(s, a, r, s_next, 0, terminated, truncated)
            if agent.last_loss is not None:
                episode_losses.append(agent.last_loss)

            s = s_next
            done = terminated or truncated

        current_eps = agent.epsilon
        agent.decay_epsilon()

        avg_ep_loss = float(np.mean(episode_losses)) if episode_losses else 0.0

        history.append({
            "episode": ep,
            "reward": episode_reward,
            "step_count": info["step_count"],
            "collision_attempts": info["collision_attempts"],
            "is_success": 1 if info["is_success"] else 0,
            "charged_type": info["charged_type"] or "none",
            "epsilon": current_eps,
            "loss": avg_ep_loss,
        })

        if ep % log_interval == 0 or ep == 1 or ep == episodes:
            window = history[-min(len(history), 50):]
            avg_rew = np.mean([h["reward"] for h in window])
            avg_steps = np.mean([h["step_count"] for h in window])
            avg_cols = np.mean([h["collision_attempts"] for h in window])
            avg_loss = np.mean([h["loss"] for h in window])
            sr = np.mean([h["is_success"] for h in window]) * 100.0
            elapsed = time.perf_counter() - start_time

            print(
                f"Ep {ep:4d}/{episodes} | "
                f"Reward: {episode_reward:7.1f} (avg50: {avg_rew:6.1f}) | "
                f"Steps: {info['step_count']:2d} (avg50: {avg_steps:4.1f}) | "
                f"Loss: {avg_loss:7.2f} | "
                f"Cols: {info['collision_attempts']:2d} (avg50: {avg_cols:3.1f}) | "
                f"Success: {sr:5.1f}% | "
                f"Eps: {current_eps:5.3f} | "
                f"Time: {elapsed:5.2f}s"
            )

    total_train_time = time.perf_counter() - start_time
    print(f"-> Hoàn thành huấn luyện DQN trong {total_train_time:.3f} giây. Tổng bước học: {agent.learn_step_counter}")
    return history, total_train_time


def evaluate_dqn(
    env: EVChargingEnv,
    agent: DQNAgent,
    eval_episodes: int,
    scenario_id: str,
    seed: int,
) -> dict[str, Any]:
    """Đánh giá tác tử DQN với chính sách tham lam tuyệt đối (eval_mode=True)."""
    eval_start = time.perf_counter()
    rewards: list[float] = []
    steps: list[int] = []
    collisions: list[int] = []
    successes: list[int] = []

    for ep in range(1, eval_episodes + 1):
        if ep == 1:
            s, info = env.reset(seed=seed + 10000, options={"scenario": scenario_id})
        else:
            s, info = env.reset(options={"scenario": scenario_id})

        episode_reward = 0.0
        done = False

        while not done:
            a = agent.select_action(s, eval_mode=True)
            s_next, r, terminated, truncated, info = env.step(a)
            episode_reward += r
            s = s_next
            done = terminated or truncated

        rewards.append(episode_reward)
        steps.append(info["step_count"])
        collisions.append(info["collision_attempts"])
        successes.append(1 if info["is_success"] else 0)

    eval_time = time.perf_counter() - eval_start

    metrics = {
        "scenario_id": scenario_id,
        "seed": seed,
        "eval_episodes": eval_episodes,
        "success_rate": float(np.mean(successes) * 100.0),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "mean_steps": float(np.mean(steps)),
        "std_steps": float(np.std(steps)),
        "mean_collisions": float(np.mean(collisions)),
        "eval_time": float(eval_time),
    }

    print(
        f"\n[KẾT QUẢ ĐÁNH GIÁ {eval_episodes} EPISODES - {scenario_id} - SEED {seed}]\n"
        f"  * Tỷ lệ thành công (Success Rate) : {metrics['success_rate']:5.1f}%\n"
        f"  * Phần thưởng trung bình (Reward)  : {metrics['mean_reward']:6.2f} +/- {metrics['std_reward']:5.2f} "
        f"[Min: {metrics['min_reward']:.1f}, Max: {metrics['max_reward']:.1f}]\n"
        f"  * Số bước trung bình (Steps)     : {metrics['mean_steps']:5.2f} +/- {metrics['std_steps']:4.2f}\n"
        f"  * Số lần va chạm TB (Collisions) : {metrics['mean_collisions']:5.2f}\n"
        f"  * Thời gian đánh giá             : {metrics['eval_time']:5.3f}s"
    )
    return metrics


def save_history_to_csv(history: list[dict[str, Any]], filepath: str) -> None:
    """Lưu lịch sử huấn luyện ra tệp CSV."""
    if not history:
        return
    abs_path = os.path.abspath(filepath)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    keys = list(history[0].keys())
    with open(abs_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)
    print(f"-> Đã lưu lịch sử huấn luyện vào: {abs_path}")


def run_experiment_single_seed(
    scenario_id: str,
    seed: int,
    episodes: int,
    eval_episodes: int,
    lr: float,
    gamma: float,
    epsilon: float,
    epsilon_min: float,
    epsilon_decay: float,
    buffer_capacity: int,
    batch_size: int,
    target_update_freq: int,
    map_name: str,
    log_interval: int,
    save_dir: str,
    log_dir: str,
    save_default_model: bool = False,
) -> dict[str, Any]:
    """Chạy trọn gói huấn luyện và đánh giá trên 1 seed cụ thể."""
    env = EVChargingEnv(map_name=map_name, obs_type="box", render_mode=None)
    state_dim = int(env.observation_space.shape[0])

    agent = DQNAgent(
        state_dim=state_dim,
        action_space=env.action_space.n,
        lr=lr,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        target_update_freq=target_update_freq,
        seed=seed,
    )

    history, train_time = train_dqn(
        env=env,
        agent=agent,
        episodes=episodes,
        scenario_id=scenario_id,
        seed=seed,
        log_interval=log_interval,
    )

    eval_metrics = evaluate_dqn(
        env=env,
        agent=agent,
        eval_episodes=eval_episodes,
        scenario_id=scenario_id,
        seed=seed,
    )
    eval_metrics["train_time"] = train_time

    model_filename = f"dqn_{scenario_id}_seed{seed}.pth"
    model_path = os.path.join(save_dir, model_filename)
    agent.save(model_path)
    print(f"-> Đã lưu trọng số DQN vào: {model_path}")

    if save_default_model:
        default_model_path = os.path.join(save_dir, "dqn.pth")
        agent.save(default_model_path)
        print(f"-> Đã lưu trọng số DQN mặc định vào: {default_model_path}")

    csv_filename = f"train_dqn_{scenario_id}_seed{seed}.csv"
    csv_path = os.path.join(log_dir, csv_filename)
    save_history_to_csv(history, csv_path)

    env.close()
    return eval_metrics


def main() -> None:
    """Hàm thực thi chính."""
    args = parse_args()

    print("=" * 70)
    print("CHƯƠNG TRÌNH HUẤN LUYỆN & ĐÁNH GIÁ DQN (PYTORCH) CHO EV CHARGING")
    print("=" * 70)
    print(f"Kịch bản        : {args.scenario}")
    print(f"Bản đồ lưới     : {args.map}")
    print(f"Số episodes     : {args.episodes}")
    print(f"Số eps đánh giá : {args.eval_episodes}")
    print(f"Siêu tham số    : lr={args.lr}, gamma={args.gamma}, batch={args.batch_size}, C={args.target_update}")
    print(f"Epsilon         : init={args.epsilon}, min={args.epsilon_min}, decay={args.epsilon_decay}")

    seeds_to_run = config.SEEDS if args.all_seeds else [args.seed]
    print(f"Danh sách seeds : {seeds_to_run}")
    print("=" * 70)

    all_metrics: list[dict[str, Any]] = []

    for idx, seed in enumerate(seeds_to_run):
        save_default = (len(seeds_to_run) == 1) or (idx == 0)
        metrics = run_experiment_single_seed(
            scenario_id=args.scenario,
            seed=seed,
            episodes=args.episodes,
            eval_episodes=args.eval_episodes,
            lr=args.lr,
            gamma=args.gamma,
            epsilon=args.epsilon,
            epsilon_min=args.epsilon_min,
            epsilon_decay=args.epsilon_decay,
            buffer_capacity=args.buffer_capacity,
            batch_size=args.batch_size,
            target_update_freq=args.target_update,
            map_name=args.map,
            log_interval=args.log_interval,
            save_dir=args.save_dir,
            log_dir=args.log_dir,
            save_default_model=save_default,
        )
        all_metrics.append(metrics)

    if len(all_metrics) > 1:
        print("\n" + "=" * 80)
        print(f"BẢNG TỔNG HỢP KẾT QUẢ ĐÁNH GIÁ DQN TRÊN {len(all_metrics)} SEEDS ({args.scenario})")
        print("=" * 80)
        print(f"{'Seed':<8} | {'Success Rate (%)':<18} | {'Mean Reward':<16} | {'Mean Steps':<12} | {'Mean Cols':<11} | {'Train Time':<10}")
        print("-" * 80)
        for m in all_metrics:
            print(
                f"{m['seed']:<8} | "
                f"{m['success_rate']:<18.1f} | "
                f"{m['mean_reward']:>7.2f} +/- {m['std_reward']:<5.2f} | "
                f"{m['mean_steps']:<12.2f} | "
                f"{m['mean_collisions']:<11.2f} | "
                f"{m['train_time']:>8.2f}s"
            )
        print("-" * 80)

        avg_sr = np.mean([m["success_rate"] for m in all_metrics])
        std_sr = np.std([m["success_rate"] for m in all_metrics])
        avg_rew = np.mean([m["mean_reward"] for m in all_metrics])
        std_rew = np.std([m["mean_reward"] for m in all_metrics])
        avg_stp = np.mean([m["mean_steps"] for m in all_metrics])
        avg_col = np.mean([m["mean_collisions"] for m in all_metrics])
        avg_time = np.mean([m["train_time"] for m in all_metrics])

        print(
            f"{'TRUNG BÌNH':<8} | "
            f"{avg_sr:>5.1f} +/- {std_sr:<10.1f} | "
            f"{avg_rew:>7.2f} +/- {std_rew:<5.2f} | "
            f"{avg_stp:<12.2f} | "
            f"{avg_col:<11.2f} | "
            f"{avg_time:>8.2f}s"
        )
        print("=" * 80)


if __name__ == "__main__":
    main()
