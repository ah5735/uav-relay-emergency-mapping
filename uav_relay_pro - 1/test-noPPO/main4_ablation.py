import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import time
import json
import csv
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

from environment import Environment
from trigger import Trigger
from optimizer import PSOOptimizer
from deploy import RelayDeployer

def generate_z_shape_traj(x_min, x_max, y_min, y_max, z, passes, points=100):
    xs = np.linspace(x_min, x_max, passes)
    traj = []
    for i, x in enumerate(xs):
        ys = np.linspace(y_min, y_max, points) if i % 2 == 0 else np.linspace(y_max, y_min, points)
        for y in ys:
            traj.append((x, y, z))
    return traj

class EnhancedSimulator:
    def __init__(self, cfg):
        self.cfg = cfg
        self._build_env()
        self._build_components()
        self._init_logging()
        self.comm_imp_hist = deque(maxlen=100)
        self.conv_speed_hist = deque(maxlen=100)

    def _build_env(self):
        envc = self.cfg['environment']
        grid = int(envc['area_size'] / envc['cell_size'])
        np.random.seed(envc['seed'])
        dsm = np.zeros((grid, grid))
        ob = envc['obstacles']
        for _ in range(ob['num_blocks']):
            x, y = np.random.randint(0, grid - 50, 2)
            w, h = np.random.randint(30, 100, 2)
            dsm[x:x + w, y:y + h] = np.random.uniform(ob['min_height'], ob['max_height'])
        self.env = Environment(dsm_map=dsm, cell_size=envc['cell_size'])

        trajc = self.cfg['trajectories']
        area = envc['area_size']
        self.uav1 = generate_z_shape_traj(0, area / 2, 0, area, trajc['altitude'], trajc['num_passes'])
        self.uav2 = generate_z_shape_traj(area / 2, area, 0, area, trajc['altitude'], trajc['num_passes'])
        self.steps = min(len(self.uav1), len(self.uav2))
        self.base = tuple(self.cfg['base_station'])

    def _init_logging(self):
        self.log_f = open('ablation_sim_log.csv', 'w', newline='')
        self.writer = csv.writer(self.log_f)
        self.writer.writerow([
            't(step)', 'avg_snr_db(dB)', 'total_cap(Mbps)', 'triggered(0/1)',
            'comm_imp(Mbps)', 'convergence_speed(Mbps/s)', 'reward',
            'pso_particles', 'pso_iterations', 'pso_w_max', 'pso_w_min',
            'pso_c1', 'pso_c2', 'pso_move_penalty',
            'relay_jump(m)', 'failure_flag(0/1)', 'optimization_time(s)'
        ])
        self.metrics = {
            'trigger_count': 0,
            'comm_improvement': [],
            'convergence_speed': [],
            'rewards': [],
            'pso_params_history': []
        }

    def _build_components(self):
        self.trigger = Trigger(**self.cfg['trigger'])
        self.optimizer = PSOOptimizer(**self.cfg['optimizer'])
        self.deployer = RelayDeployer(**self.cfg['deployer'])
        # 记录
        self.snr_hist = deque(maxlen=10)
        self.comm_imps = deque(maxlen=10)
        self.convergence_speeds = deque(maxlen=10)
        self.success_rate = 0.5
        self.successful_optimizations = 0
        self.total_optimizations = 0

    def _update_success_rate(self, comm_improvement):
        self.total_optimizations += 1
        if comm_improvement > 0:
            self.successful_optimizations += 1
        self.success_rate = self.successful_optimizations / self.total_optimizations

    def run(self):
        relay_traj = []
        prev_relay = self.deployer.get_position()

        for t in range(self.steps):
            p1, p2 = self.uav1[t], self.uav2[t]
            relay = self.deployer.get_position()

            snrs = [10 * np.log10(self.env.get_snr(u, relay)) for u in (p1, p2)]
            avg_snr = float(np.mean(snrs))
            caps = [min(self.env.get_capacity(u, relay), self.env.get_capacity(relay, self.base))
                    for u in (p1, p2)]
            total_cap = float(sum(caps))
            self.snr_hist.append(avg_snr)

            trig = (t == 0) or self.trigger.should_trigger(avg_snr, total_cap, t)
            comm_imp = 0.0
            convergence_speed = 0.0
            reward = 0.0
            relay_jump = float('nan')
            failure_flag = 0
            opt_time = 0.0

            if trig:
                self.metrics['trigger_count'] += 1

                prev_cap = total_cap
                # 固定PSO参数
                start = time.time()
                new_target = self.optimizer.optimize(self.env, [p1, p2], self.base, relay)
                opt_time = time.time() - start

                self.deployer.set_target(new_target)

                caps2 = [min(self.env.get_capacity(u, new_target), self.env.get_capacity(new_target, self.base))
                         for u in (p1, p2)]
                new_cap = float(sum(caps2))
                comm_imp = new_cap - prev_cap
                self.comm_imps.append(comm_imp)
                self._update_success_rate(comm_imp)

                convergence_speed = comm_imp / max(opt_time, 0.001)
                self.convergence_speeds.append(convergence_speed)

                # 奖励计算（不用于训练，仅输出）
                mean_ci = np.mean(self.comm_imp_hist) if self.comm_imp_hist else 1.0
                std_ci = np.std(self.comm_imp_hist) if self.comm_imp_hist else 1.0
                mean_cv = np.mean(self.conv_speed_hist) if self.conv_speed_hist else 1.0
                std_cv = np.std(self.conv_speed_hist) if self.conv_speed_hist else 1.0
                norm_ci = (comm_imp - mean_ci) / (std_ci + 1e-6)
                norm_cv = (convergence_speed - mean_cv) / (std_cv + 1e-6)
                reward = float(np.tanh(norm_ci + 0.5 * norm_cv) * 5)

                self.comm_imp_hist.append(comm_imp)
                self.conv_speed_hist.append(convergence_speed)
                self.metrics['comm_improvement'].append(comm_imp)
                self.metrics['convergence_speed'].append(convergence_speed)
                self.metrics['rewards'].append(reward)

                new_pos = self.deployer.update(dt=1.0)
                relay_jump = np.linalg.norm(np.array(new_pos) - np.array(prev_relay))
                prev_relay = new_pos
                relay_traj.append(new_pos)

                failure_flag = int((comm_imp < 0) or (reward < 0))

                self.writer.writerow([
                    t, avg_snr, total_cap, int(trig),
                    comm_imp, convergence_speed, reward,
                    self.optimizer.num_particles,
                    self.optimizer.num_iterations,
                    self.optimizer.w_max,
                    self.optimizer.w_min,
                    self.optimizer.c1,
                    self.optimizer.c2,
                    self.optimizer.move_penalty_coeff,
                    relay_jump,
                    failure_flag,
                    opt_time
                ])

            else:
                new_pos = self.deployer.get_position()
                relay_traj.append(new_pos)
                self.writer.writerow([
                    t, avg_snr, total_cap, int(trig),
                    comm_imp, convergence_speed, reward,
                    self.optimizer.num_particles,
                    self.optimizer.num_iterations,
                    self.optimizer.w_max,
                    self.optimizer.w_min,
                    self.optimizer.c1,
                    self.optimizer.c2,
                    self.optimizer.move_penalty_coeff,
                    float('nan'),
                    0,
                    0.0
                ])

        self.log_f.close()
        print("✅ 消融实验仿真完成，日志保存在 ablation_sim_log.csv")
        print(f"📊 总触发次数: {self.metrics['trigger_count']}, 成功率: {self.success_rate:.3f}")
        return relay_traj, self.metrics['rewards']

    def save_results(self, traj, rewards):
        out = {
            'trigger_count': int(self.metrics['trigger_count']),
            'avg_comm_improvement': float(np.mean(self.metrics['comm_improvement'])) if self.metrics['comm_improvement'] else 0.0,
            'avg_convergence_speed': float(np.mean(self.metrics['convergence_speed'])) if self.metrics['convergence_speed'] else 0.0,
            'avg_reward': float(np.mean(rewards)) if rewards else 0.0,
            'success_rate': float(self.success_rate),
            'total_optimizations': int(self.total_optimizations),
        }
        with open('ablation_simulation_results.json', 'w') as f:
            json.dump(out, f, indent=2)
        print("📈 消融实验统计结果已保存 ablation_simulation_results.json")

    def visualize(self, traj, rewards):
        traj = np.array(traj)
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        u1 = np.array(self.uav1); u2 = np.array(self.uav2)
        plt.plot(u1[:, 0], u1[:, 1], 'b-', label='UAV1', alpha=0.7)
        plt.plot(u2[:, 0], u2[:, 1], 'r-', label='UAV2', alpha=0.7)
        plt.plot(traj[:, 0], traj[:, 1], 'g--', label='Relay', linewidth=2)
        plt.scatter(*self.base[:2], c='black', s=100, marker='s', label='Base Station')
        plt.legend(); plt.title('Trajectories'); plt.axis('equal'); plt.grid(True)
        plt.xlabel('X (m)'); plt.ylabel('Y (m)')

        plt.subplot(1, 2, 2)
        if self.metrics['comm_improvement']:
            plt.plot(self.metrics['comm_improvement'], 'b-', label='Comm Improvement', alpha=0.7)
        if self.metrics['convergence_speed']:
            plt.plot(self.metrics['convergence_speed'], 'r-', label='Convergence Speed', alpha=0.7)
        if rewards:
            plt.plot(rewards, 'g-', label='Rewards', alpha=0.7)
        plt.legend(); plt.title('Performance Metrics'); plt.grid(True)
        plt.xlabel('Optimization Step'); plt.ylabel('Value')
        plt.tight_layout()
        plt.savefig('ablation_simulation_results.png', dpi=300, bbox_inches='tight')
        plt.show()

def create_default_config():
    return {
        'environment': {
            'area_size': 500, 'cell_size': 1.0, 'seed': 41,
            'obstacles': {'num_blocks': 15, 'min_height': 50, 'max_height': 120}
        },
        'trajectories': {'altitude': 80, 'num_passes': 5},
        'base_station': [0, 0, 10],
        'trigger': {
            'avg_snr_thresh': 0.9, 'snr_fluct_thresh': 3.0,
            'avg_cap_thresh': 0.9, 'cap_fluct_thresh': 2.0, 'time_interval': 50
        },
        'optimizer': {
            'num_particles': 30, 'num_iterations': 50,
            'w_max': 0.8, 'w_min': 0.3, 'c1': 2.0, 'c2': 2.0,
            'z_min': 20.0, 'z_max': 120.0,
            'penalty_coeff': 100.0, 'move_penalty_coeff': 0.05,
            'seed': 41
        },
        'deployer': {
            'init_pos': (10, 10, 50), 'max_speed_xy': 10.0, 'max_speed_z': 2.0,
            'bounds': (0, 0, 10, 1000, 1000, 150)
        }
    }

def main():
    print("🎯 Ablation Experiment: Pure PSO, No PPO")
    cfg = create_default_config()
    sim = EnhancedSimulator(cfg)
    traj, rewards = sim.run()
    sim.save_results(traj, rewards)
    sim.visualize(traj, rewards)

if __name__ == "__main__":
    main()
