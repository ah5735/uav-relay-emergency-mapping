import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class LightweightPPOAgent:
    def __init__(
        self,
        state_dim=4,            # [snr_change, convergence_speed, success_rate, comm_improvement]
        action_dim=3,           # [search_radius_multiplier, population_multiplier, update_frequency]
        lr=3e-4,
        gamma=0.99,
        eps_clip=0.2,
        k_epochs=3,
        entropy_coef=0.01,
        value_coef=0.5,
        max_grad_norm=0.5,
        device='cpu'
    ):
        self.device = device
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

        # Actor 网络：输出 action_dim 维度，激活 Tanh
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, action_dim),
            nn.Tanh()
        ).to(device)

        # Critic 网络：输出一个值
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        ).to(device)

        # 优化器
        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=lr
        )

        # 缓存
        self.states = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []

        self.update_count = 0

    def extract_state(self, env_info):
        """
        env_info 中只含以下字段：
          - snr_history: list of recent avg_snr
          - convergence_speed: float
          - success_rate: float
          - comm_improvement: float
        我们用 snr 变化率 替代整个历史序列
        """
        history = env_info.get('snr_history', [])
        if len(history) >= 2:
            snr_change = (history[-1] - history[-2]) / max(abs(history[-2]), 1e-6)
            snr_change = np.clip(snr_change, -1, 1)
        else:
            snr_change = 0.0

        convergence = np.clip(env_info.get('convergence_speed', 0.0), -1, 1)
        success_rate = np.clip(env_info.get('success_rate', 0.0), 0, 1)
        comm_imp = np.clip(env_info.get('comm_improvement', 0.0), -1, 1)

        state = np.array([snr_change, convergence, success_rate, comm_imp], dtype=np.float32)
        return state

    def get_action(self, state, deterministic=False):
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(state_tensor)
        if deterministic:
            action = logits
        else:
            # 加高斯噪声鼓励探索
            noise_std = self.entropy_coef
            noise = torch.randn_like(logits) * noise_std
            action = logits + noise
        action = action.clamp(-1, 1)
        # 计算 log_prob：假设高斯(μ=logits, σ=1)
        log_prob = -0.5 * ((action - logits)**2).sum(dim=1)
        value = self.critic(state_tensor).squeeze(1)
        return (
            action.squeeze(0).cpu().numpy(),
            log_prob.item(),
            value.item()
        )

    def map_action_to_params(self, action):
        """
        action: [-1,1]^3
        映射到：
          - search_radius_multiplier: [0.5,1.5]
          - population_multiplier:  [0.5,1.5]
          - update_frequency: int in [1,10]
        """
        a0, a1, a2 = action
        sr = 0.5 + (a0 + 1)/2       # [0.5,1.5]
        pm = 0.5 + (a1 + 1)/2       # [0.5,1.5]
        uf = int(1 + ((a2 + 1)/2)*9)  # [1,10]
        return {
            'search_radius_multiplier': sr,
            'population_multiplier': pm,
            'update_frequency': uf
        }

    def store_transition(self, state, action, log_prob, value, reward, done):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def compute_advantages(self):
        # 计算 GAE-less 返回和优势
        returns = []
        R = 0
        for r, d in zip(reversed(self.rewards), reversed(self.dones)):
            if d:
                R = 0
            R = r + self.gamma * R
            returns.insert(0, R)
        returns = torch.tensor(returns, device=self.device, dtype=torch.float32)
        values = torch.tensor(self.values, device=self.device, dtype=torch.float32)
        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return returns, advantages

    def update(self):
        if len(self.states) < 32:
            return
        states = torch.tensor(self.states, device=self.device, dtype=torch.float32)
        actions = torch.tensor(self.actions, device=self.device, dtype=torch.float32)
        old_log_probs = torch.tensor(self.log_probs, device=self.device, dtype=torch.float32)

        returns, advantages = self.compute_advantages()

        for _ in range(self.k_epochs):
            logits = self.actor(states)
            log_probs = -0.5 * ((actions - logits)**2).sum(dim=1)
            ratios = torch.exp(log_probs - old_log_probs)

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            values = self.critic(states).squeeze(1)
            value_loss = F.mse_loss(values, returns)

            entropy = -((logits)**2).sum(dim=1).mean()
            entropy_loss = -self.entropy_coef * entropy

            loss = policy_loss + self.value_coef * value_loss + entropy_loss

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.actor.parameters()) + list(self.critic.parameters()),
                self.max_grad_norm
            )
            self.optimizer.step()

        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.dones.clear()
        self.update_count += 1
        print(f"[PPO Update #{self.update_count}]")

    def compute_reward(self, comm_improvement, convergence_speed):
        # 奖励只基于通量改善和收敛速度
        r = comm_improvement * 10.0 + convergence_speed * 2.0
        return float(np.clip(r, -10, 10))

    def save_model(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'update_count': self.update_count
        }, path)
        print(f"[PPO] 模型已保存到 {path}")

    def load_model(self, path):
        if os.path.exists(path):
            ckpt = torch.load(path, map_location=self.device)
            self.actor.load_state_dict(ckpt['actor'])
            self.critic.load_state_dict(ckpt['critic'])
            self.optimizer.load_state_dict(ckpt['optimizer'])
            self.update_count = ckpt.get('update_count', 0)
            print(f"[PPO] 已加载模型 {path}")
        else:
            print(f"[PPO] 未找到模型 {path}, 使用随机初始化")
