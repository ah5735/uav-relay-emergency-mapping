import numpy as np

class PSOOptimizer:
    def __init__(
        self,
        num_particles=30,
        num_iterations=50,
        w_max=0.9,
        w_min=0.4,
        c1=2.0,
        c2=2.0,
        z_min=10.0,
        z_max=120.0,
        penalty_coeff=1000.0,
        move_penalty_coeff=1.0,
        seed=None,
    ):
        """
        PSO 优化器初始化
        :param num_particles: 粒子数量
        :param num_iterations: 迭代次数
        :param w_max: 惯性权重初值（越大越重视历史速度）
        :param w_min: 惯性权重末值（越小速度更新更迅速）
        :param c1: 认知系数（粒子自身经验权重）
        :param c2: 社会系数（全局经验权重）
        :param z_min / z_max: 中继 UAV 合法飞行高度范围
        :param penalty_coeff: 越界或高度违规时的软约束惩罚系数
        :param move_penalty_coeff: 部署跳动距离惩罚系数
        :param seed: 随机种子，保证结果可复现
        """
        self.num_particles = num_particles
        self.num_iterations = num_iterations
        self.w_max = w_max
        self.w_min = w_min
        self.c1 = c1
        self.c2 = c2
        self.z_min = z_min
        self.z_max = z_max
        self.penalty_coeff = penalty_coeff
        self.move_penalty_coeff = move_penalty_coeff
        self.rng = np.random.RandomState(seed)

    def optimize(self, env, uav_positions, base_position, prev_best=None):
        """
        运行 PSO，搜索最佳中继 UAV 部署点
        :param env: Environment 实例（包含 get_capacity 等方法）
        :param uav_positions: 测绘 UAV 列表 [(x,y,z), ...]
        :param base_position: 基站坐标 (x,y,z)
        :param prev_best: 上一次部署点 (x,y,z)，用于 warm start（可选）
        :return: best_position: 最佳部署坐标 (x, y, z)
        """
        # 地图可用范围（单位：米）
        max_x = env.map_w * env.cell_size
        max_y = env.map_h * env.cell_size

        # 初始化粒子位置与速度
        particles = np.zeros((self.num_particles, 3))
        velocities = np.zeros_like(particles)
        for i in range(self.num_particles):
            if prev_best is not None and i == 0:
                # 第一个粒子用上次最优位置做 warm start
                particles[i] = np.array(prev_best)
            else:
                particles[i, 0] = self.rng.uniform(0, max_x)
                particles[i, 1] = self.rng.uniform(0, max_y)
                particles[i, 2] = self.rng.uniform(self.z_min, self.z_max)
            velocities[i] = np.zeros(3)

        # 个体最优与全局最优初始化
        pbest = particles.copy()
        pbest_scores = np.array([
            self._fitness(env, pos, uav_positions, base_position, prev_best)
            for pos in pbest
        ])
        gbest_idx = np.argmax(pbest_scores)
        gbest = pbest[gbest_idx].copy()
        gbest_score = pbest_scores[gbest_idx]

        # PSO 迭代
        for t in range(self.num_iterations):
            # 线性衰减惯性权重
            w = self.w_max - (self.w_max - self.w_min) * t / (self.num_iterations - 1)

            for i in range(self.num_particles):
                r1, r2 = self.rng.rand(), self.rng.rand()
                # 速度更新
                velocities[i] = (
                    w * velocities[i]
                    + self.c1 * r1 * (pbest[i] - particles[i])
                    + self.c2 * r2 * (gbest - particles[i])
                )
                # 位置更新
                particles[i] += velocities[i]

                # 软边界约束
                particles[i, 0] = np.clip(particles[i, 0], 0, max_x)
                particles[i, 1] = np.clip(particles[i, 1], 0, max_y)
                particles[i, 2] = np.clip(particles[i, 2], self.z_min, self.z_max)

                # 评估适应度
                score = self._fitness(env, particles[i], uav_positions, base_position, prev_best)

                # 更新个体最优
                if score > pbest_scores[i]:
                    pbest[i] = particles[i].copy()
                    pbest_scores[i] = score
                    # 同步更新全局最优
                    if score > gbest_score:
                        gbest = particles[i].copy()
                        gbest_score = score
            # print(
            #     f"迭代 {t + 1}/{self.num_iterations} - 最优适应度: {gbest_score:.4f} - 最优位置: ({gbest[0]:.2f}, {gbest[1]:.2f}, {gbest[2]:.2f})")

        return tuple(gbest)

    def apply_rl_adaptations(self, adapted_params):
        """
        使用 RL 策略输出的参数调整 PSO 核心超参数
        - adapted_params: dict，包含 population_multiplier, search_radius_multiplier, update_frequency
        """
        # 粒子数调整
        base_particles = self.initial_params['num_particles']
        self.num_particles = int(base_particles * adapted_params['population_multiplier'])
        self.num_particles = max(self.param_ranges['num_particles'][0],
                                 min(self.param_ranges['num_particles'][1], self.num_particles))

        # 搜索半径倍数（影响 w_max / w_min）
        sr_mult = adapted_params['search_radius_multiplier']
        self.w_max = self.initial_params['w_max'] * sr_mult
        self.w_min = self.initial_params['w_min'] * (0.5 + 0.5 * sr_mult)

        # 迭代次数调整
        base_iter = self.initial_params['num_iterations']
        freq_ratio = adapted_params['update_frequency'] / 5.0
        self.num_iterations = int(base_iter * freq_ratio)
        self.num_iterations = max(self.param_ranges['num_iterations'][0],
                                  min(self.param_ranges['num_iterations'][1], self.num_iterations))

        # 剩余参数维持默认初始值
        self.c1 = self.initial_params['c1']
        self.c2 = self.initial_params['c2']
        self.penalty_coeff = self.initial_params['penalty_coeff']

        # 参数裁剪
        self.w_max = max(self.param_ranges['w_max'][0], min(self.param_ranges['w_max'][1], self.w_max))
        self.w_min = max(self.param_ranges['w_min'][0], min(self.param_ranges['w_min'][1], self.w_min))

        print(f"🧠 PSO 参数已调整：particles={self.num_particles}, iters={self.num_iterations}, "
              f"w=[{self.w_min:.2f},{self.w_max:.2f}]")

    def _fitness(self, env, relay_pos, uav_positions, base_position, prev_best):
        """
        目标函数：通信能力 - 约束惩罚 - 跳动惩罚
        :return: fitness 值（越大越好）
        """
        # 1. 通信容量指标（取测绘 UAV->中继 和 中继->基站 的最小段，然后求和）
        total_capacity = 0.0
        for uav in uav_positions:
            cap1 = env.get_capacity(uav, relay_pos)
            cap2 = env.get_capacity(relay_pos, base_position)
            total_capacity += min(cap1, cap2)

        # 2. 软约束惩罚：超出地理或高度边界时
        penalty = 0.0
        x, y, z = relay_pos
        max_x = env.map_w * env.cell_size
        max_y = env.map_h * env.cell_size
        # 计算超界距离
        dx = max(0, -x) + max(0, x - max_x)
        dy = max(0, -y) + max(0, y - max_y)
        dz = max(0, self.z_min - z) + max(0, z - self.z_max)
        penalty += self.penalty_coeff * (dx + dy + dz)

        # 3. 跳动惩罚：限制每次部署的移动幅度
        if prev_best is not None:
            dist = np.linalg.norm(np.array(relay_pos) - np.array(prev_best))
            penalty += self.move_penalty_coeff * dist

        return total_capacity - penalty


# 示例调用（可放在 main.py 里测试）
if __name__ == '__main__':
    from environment import Environment

    # 合成 DSM（示例）
    h, w = 80, 80
    dsm = np.zeros((h, w))
    dsm[30:50, 30:50] = 0  # 中央障碍

    env = Environment(dsm_map=dsm, cell_size=1.0)
    uav_positions = [(0, 10, 0), (40, 20, 80)]
    base_position = (20, 20, 0)
    optimizer = PSOOptimizer(num_particles=25, num_iterations=50, seed=42)

    best_pos = optimizer.optimize(env, uav_positions, base_position, prev_best=(40,40,80))
    print("最佳部署点:", best_pos)
