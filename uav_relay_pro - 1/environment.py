import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean

class Environment:
    def __init__(self, dsm_map, cell_size=1.0):
        """
        初始化环境
        :param dsm_map: 2D numpy array，表示DSM地形高度图（单位：米）
        :param cell_size: 每个 DSM 栅格对应的真实大小（米），例如 1m×1m
        """
        self.dsm = dsm_map
        self.cell_size = cell_size
        self.map_h, self.map_w = dsm_map.shape
        self.survey_uavs = []

        # ⚙️ 发射机/信道参数（可根据实际情况修改）
        self.Pt_dBm = 20            # 发射功率 (dBm)
        self.fc = 2.4e9             # 通信频率 (Hz)
        self.B = 10e6               # 带宽 (Hz)
        self.N0_dBmHz = -174        # 噪声谱密度 (dBm/Hz)
        self.gamma = 2.5            # 路径损耗指数
        self.LOS_penalty_dB = 0     # LOS 额外损耗
        self.NLOS_penalty_dB = 40   # NLOS 额外损耗

    def is_los(self, p1, p2):
        # 保持不变...
        num_points = 50
        xs = np.linspace(p1[0], p2[0], num_points)
        ys = np.linspace(p1[1], p2[1], num_points)
        zs = np.linspace(p1[2], p2[2], num_points)
        for i in range(num_points):
            x_idx = int(xs[i] / self.cell_size)
            y_idx = int(ys[i] / self.cell_size)
            if 0 <= x_idx < self.map_w and 0 <= y_idx < self.map_h:
                if zs[i] < self.dsm[y_idx, x_idx]:
                    return False
        return True

    def get_block_ratio(self, p1, p2):
        # 保持不变...
        num_points = 50
        xs = np.linspace(p1[0], p2[0], num_points)
        ys = np.linspace(p1[1], p2[1], num_points)
        zs = np.linspace(p1[2], p2[2], num_points)
        blocked = 0
        for i in range(num_points):
            x_idx = int(xs[i] / self.cell_size)
            y_idx = int(ys[i] / self.cell_size)
            if 0 <= x_idx < self.map_w and 0 <= y_idx < self.map_h:
                if zs[i] < self.dsm[y_idx, x_idx]:
                    blocked += 1
        return blocked / num_points

    def get_snr(self, tx_pos, rx_pos):
        """
        返回线性 SNR（0~∞），内部做了 dB 限幅。
        """
        d = euclidean(tx_pos, rx_pos) + 1e-6
        block_ratio = self.get_block_ratio(tx_pos, rx_pos)

        # 参考路径损耗
        c = 3e8
        d0 = 1.0
        PL_d0 = 20 * np.log10(4 * np.pi * d0 * self.fc / c)
        path_loss_dB = PL_d0 + 10 * self.gamma * np.log10(d / d0)

        # 总损耗
        penalty_dB = self.LOS_penalty_dB + block_ratio * (self.NLOS_penalty_dB - self.LOS_penalty_dB)
        Pr_dBm = self.Pt_dBm - path_loss_dB - penalty_dB

        # 噪声水平
        N0_dBm = self.N0_dBmHz + 10 * np.log10(self.B)
        SNR_dB = Pr_dBm - N0_dBm
        SNR_dB = max(SNR_dB, -20)

        return 10 ** (SNR_dB / 10)

    def get_snr_db(self, tx_pos, rx_pos):
        """
        直接返回限幅后的 SNR（单位 dB），便于调试/绘图。
        """
        snr_linear = self.get_snr(tx_pos, rx_pos)
        return 10 * np.log10(snr_linear)

    def get_capacity(self, tx_pos, rx_pos):
        """
        返回香农容量（单位：Mbps）。
        """
        snr = self.get_snr(tx_pos, rx_pos)
        return self.B * np.log2(1 + snr) / 1e6

    # 其余方法保持不变...

def test_snr_vs_distance(env, tx, d_min=1, d_max=500, n=100):
    distances = np.linspace(d_min, d_max, n)
    snr_db = [env.get_snr_db(tx, (d, 0, tx[2])) for d in distances]

    print("距离 (m) 前5:", np.round(distances[:5],1), "... 后5:", np.round(distances[-5:],1))
    print("SNR(dB) 前5:", np.round(snr_db[:5],2), "... 后5:", np.round(snr_db[-5:],2))

    plt.figure(figsize=(6,3))
    plt.plot(distances, snr_db, lw=2)
    plt.xlabel("Distance (m)")
    plt.ylabel("SNR (dB)")
    plt.title("SNR vs. Distance")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def test_capacity_vs_distance(env, tx, d_min=1, d_max=500, n=100):
    distances = np.linspace(d_min, d_max, n)
    caps = [env.get_capacity(tx, (d, 0, tx[2])) for d in distances]

    print("距离 (m) 前5:", np.round(distances[:5],1), "... 后5:", np.round(distances[-5:],1))
    print("Capacity(Mbps) 前5:", np.round(caps[:5],2), "... 后5:", np.round(caps[-5:],2))

    plt.figure(figsize=(6,3))
    plt.plot(distances, caps, lw=2)
    plt.xlabel("Distance (m)")
    plt.ylabel("Capacity (Mbps)")
    plt.title("Capacity vs. Distance")
    plt.grid(True)
    plt.tight_layout()
    plt.show()