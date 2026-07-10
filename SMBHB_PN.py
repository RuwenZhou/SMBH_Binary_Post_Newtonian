import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import time
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 物理常数
G = 6.67430e-11  # 引力常数 (m^3 kg^-1 s^-2)
Msun = 1.989e30  # 太阳质量 (kg)
c = 3e8          # 光速 (m/s)

def simulate_binary_flares(m2_solar, q, t_max_multiple, 
                           p_multiple, e, inclination, Omega, omega, f0, 
                           theta, phi,
                           disk_thickness_multiple, integrator, rtol, atol,
                           plot_results, save_path=None):
    """
    Simulate a compact object/small black hole crossing the accretion disk of
    a primary supermassive black hole in Newtonian or 2.5PN dynamics.

    Convention:
    - m1: small black hole / secondary
    - m2: large black hole / primary, assumed to host the accretion disk
    - r = r1 - r2: relative position from the large black hole to the small one
    - R_s = 2 G m2 / c^2: Schwarzschild radius of the large black hole

    参数:
    m2_solar: 大黑洞质量 (太阳质量的倍数)
    q: 质量比 m1/m2
    t_max_multiple: 模拟时间长度 (开普勒轨道周期的倍数)
    
    p_multiple: 半通径 p，以大黑洞施瓦西半径 R_s 为单位
    e: 轨道偏心率
    inclination: 轨道倾角，相对于吸积盘平面/xy 平面 (弧度)
    Omega: 升交点经度 (弧度)
    omega: 近心点幅角 (弧度)
    f0: 初始真近点角 (弧度)
    
    theta: 视线方向单位向量 n 的极角 (弧度)
    phi: 视线方向单位向量 n 的方位角 (弧度)
    
    disk_thickness_multiple: 吸积盘半厚度，以大黑洞 R_s 为单位
    integrator: 积分方法 ('Newtonian' 或 'PN25')
    rtol: 相对容差
    atol: 绝对容差
    plot_results: 是否绘制结果图表
    save_path: 可选图片保存路径；例如 "binary_flare_summary.png"
    
    返回:
    flare_times: 加入光行时修正后的观测耀斑时间列表
    """
    
    # Mass parameters. The secondary/small black hole is m1; the primary/large
    # black hole is m2 and is assumed to host the accretion disk.
    m2 = m2_solar * Msun   # 大黑洞质量 (kg)
    m1 = q * m2            # 小黑洞质量 (kg)
    m = m1 + m2            # 总质量 (kg)
    nu = m1 * m2 / m**2    # 对称质量比
    
    R_s = 2 * G * m2 / c**2  # 大黑洞施瓦西半径 (m)
    
    # Line-of-sight direction. With the convention used below, n points from
    # the binary center of mass toward the observer.
    n_x = np.sin(theta) * np.cos(phi)
    n_y = np.sin(theta) * np.sin(phi)
    n_z = np.cos(theta)
    
    # Initial Keplerian orbital elements. These are used to initialize the
    # relative orbit; the subsequent evolution can include PN corrections.
    p = p_multiple * R_s  # 半通径 (m)，以大黑洞 R_s 归一化
    a = p / (1 - e**2)    # 半长轴 (m)
    
    # Initial relative position: r points from the large black hole to the
    # small black hole.
    r = p / (1 + e * np.cos(f0))  # 瞬时轨道距离 (m)
    
    # Rotate from the orbital plane to the disk/observer coordinate frame.
    r_x = r * (np.cos(Omega) * np.cos(omega + f0) - np.cos(inclination) * np.sin(Omega) * np.sin(omega + f0))
    r_y = r * (np.sin(Omega) * np.cos(omega + f0) + np.cos(inclination) * np.cos(Omega) * np.sin(omega + f0))
    r_z = r * np.sin(inclination) * np.sin(omega + f0)
    
    # Initial relative velocity from the Newtonian conic solution.
    v_x = -np.sqrt(G * m / p) * (np.cos(Omega) * (np.sin(omega + f0) + e * np.sin(omega)) + 
                                 np.cos(inclination) * np.sin(Omega) * (np.cos(omega + f0) + e * np.cos(omega)))
    v_y = -np.sqrt(G * m / p) * (np.sin(Omega) * (np.sin(omega + f0) + e * np.sin(omega)) - 
                                 np.cos(inclination) * np.cos(Omega) * (np.cos(omega + f0) + e * np.cos(omega)))
    v_z = np.sqrt(G * m / p) * np.sin(inclination) * (np.cos(omega + f0) + e * np.cos(omega))
    
    # 初始状态向量
    initial_state = [r_x, r_y, r_z, v_x, v_y, v_z]
    
    # The integration length is scaled by the Newtonian Kepler period of the
    # initial orbit. In PN evolution this is only a reference timescale.
    orbital_period = 2 * np.pi * np.sqrt(a**3 / (G * m))  # Kepler 轨道周期 (s)
    t_max = t_max_multiple * orbital_period  # 最大模拟时间 (s)
    dt = orbital_period / 50000  # 时间步长 (s)
    t_eval = np.arange(0, t_max, dt)  # 评估时间点
    
    # 光变曲线和时间记录
    light_curve = []
    times = []
    
    # 耀斑事件记录
    source_flare_times = []
    flare_times = []
    flare_strengths = []
    prev_disk_crossing = False  # 先前的吸积盘穿越状态
    
    # 2.5PN equations of motion for the relative separation of non-spinning
    # point masses. 1PN and 2PN terms are conservative; 2.5PN is dissipative
    # gravitational-wave radiation reaction.
    def PN25(t, state):
        r_x, r_y, r_z, v_x, v_y, v_z = state    
        r_val = np.sqrt(r_x**2 + r_y**2 + r_z**2)
        v_val = np.sqrt(v_x**2 + v_y**2 + v_z**2)
        
        r_dot = np.dot([v_x, v_y, v_z], [r_x, r_y, r_z]) / r_val
        
        # PN correction coefficients in the common relative-acceleration form:
        # a = -G m / r^2 * [(1 + A) r_hat + B v].
        A_1PN = - (3 * r_dot**2 * nu) / 2 + v_val**2 + 3 * nu * v_val**2 - (G * m / r_val) * (4 + 2 * nu)
        A_2PN = (15 * r_dot**4 * nu) / 8 - (45 * r_dot**4 * nu**2) / 8 - (9 * r_dot**2 * nu * v_val**2) / 2 + \
                6 * r_dot**2 * nu**2 * v_val**2 + 3 * nu * v_val**4 - 4 * nu**2 * v_val**4 + \
                (G * m / r_val) * (-2 * r_dot**2 - 25 * r_dot**2 * nu - 2 * r_dot**2 * nu**2 - (13 * nu * v_val**2) / 2 + 2 * nu**2 * v_val**2) + \
                (G**2 * m**2 / r_val**2) * (9 + (87 * nu) / 4)
        A_25PN = (8 * G * m * nu) / (5 * r_val) * r_dot * (- (17/3) * (G * m) / r_val - 3 * v_val**2)
        
        B_1PN = -4 * r_dot + 2 * r_dot * nu
        B_2PN = (9 * r_dot**3 * nu) / 2 + 3 * r_dot**3 * nu**2 - (15 * r_dot * nu * v_val**2) / 2 - \
                2 * r_dot * nu**2 * v_val**2 + (G * m / r_val) * (2 * r_dot + (41 * r_dot * nu) / 2 + 4 * r_dot * nu**2)
        B_25PN = (8 * G * m * nu) / (5 * r_val) * (3 * G * m / r_val + v_val**2)
       
        A = A_1PN/c**2 + A_2PN/c**4 + A_25PN/c**5
        B = B_1PN/c**2 + B_2PN/c**4 + B_25PN/c**5
        
        a_x = -G * m * ((1 + A)*r_x/r_val**3 + B * v_x/r_val**2)
        a_y = -G * m * ((1 + A)*r_y/r_val**3 + B * v_y/r_val**2)
        a_z = -G * m * ((1 + A)*r_z/r_val**3 + B * v_z/r_val**2)
        
        return [v_x, v_y, v_z, a_x, a_y, a_z]
    
    # Newtonian two-body acceleration for the relative separation.
    def Newtonian(t, state):
        r_x, r_y, r_z, v_x, v_y, v_z = state
        r_val = np.sqrt(r_x**2 + r_y**2 + r_z**2)
        
        a_x = -G * m / r_val**3 * r_x
        a_y = -G * m / r_val**3 * r_y
        a_z = -G * m / r_val**3 * r_z
        
        return [v_x, v_y, v_z, a_x, a_y, a_z]
    
    # Detect crossings of the primary black hole's disk. The disk mid-plane is
    # the xy plane, so the relevant height is the relative coordinate r_z.
    def check_disk_crossing(t, state):
        nonlocal prev_disk_crossing
        
        r_x, r_y, r_z, v_x, v_y, v_z = state
        
        # Convert relative position to the small black hole's position in the
        # center-of-mass frame. This is used for the light-travel-time delay.
        r1_x = m2 / m * r_x
        r1_y = m2 / m * r_y
        r1_z = m2 / m * r_z
        
        # Finite disk half-thickness. A flare is triggered when the secondary
        # first enters this slab around the primary disk plane.
        disk_thickness = disk_thickness_multiple * R_s
        in_disk_plane = abs(r_z) < disk_thickness
        
        # Detect an entering event rather than every sample inside the disk.
        crossing = False
        flare_strength = 0
        
        if in_disk_plane and not prev_disk_crossing:
            crossing = True
            
            # Convert source-frame crossing time to observed time. With n
            # pointing toward the observer, sources closer along n arrive
            # earlier, hence the minus sign.
            delta_t = -np.dot([r1_x, r1_y, r1_z], [n_x, n_y, n_z]) / c
            observed_time = t + delta_t
            source_flare_times.append(t)
            flare_times.append(observed_time)
                    
            # Placeholder luminosity model. This code records timing only;
            # physical flare amplitudes would need disk density, velocity,
            # impact angle, cooling time, etc.
            flare_strength = 1  
            
            flare_strengths.append(flare_strength)
            # print(f"Disk crossing at t = {t:.2f} s, observed at t = {observed_time:.2f} s, flare strength: {flare_strength:.2f}")
        
        # 更新先前状态
        prev_disk_crossing = in_disk_plane
        
        # 记录光变曲线
        luminosity = 0
        if crossing:
            luminosity += flare_strength
        
        light_curve.append(luminosity)
        times.append(t)
        
        return in_disk_plane
    
    # Select equations of motion.
    if integrator == 'Newtonian':
        integrator_func = Newtonian
    elif integrator == 'PN25':
        integrator_func = PN25
    else:
        raise ValueError("integrator must be 'Newtonian' or 'PN25'")
    
    # 计算轨道
    # print("Calculating orbits...")
    start_time = time.time()
    
    sol = solve_ivp(integrator_func, [0, t_max], initial_state, t_eval=t_eval, 
                    rtol=rtol, atol=atol)
    
    end_time = time.time()
    # print(f"Orbit calculation completed, time taken: {end_time - start_time:.2f} seconds")
    
    # 提取解
    r_x, r_y, r_z, v_x, v_y, v_z = sol.y
    
    # Center-of-mass positions. Because r = r1 - r2, body 1 is the small
    # black hole and body 2 is the primary large black hole.
    r1_x = m2 / m * r_x  # 小黑洞 m1 的 x 坐标
    r1_y = m2 / m * r_y  # 小黑洞 m1 的 y 坐标
    r1_z = m2 / m * r_z  # 小黑洞 m1 的 z 坐标
    
    r2_x = -m1 / m * r_x  # 大黑洞 m2 的 x 坐标
    r2_y = -m1 / m * r_y  # 大黑洞 m2 的 y 坐标
    r2_z = -m1 / m * r_z  # 大黑洞 m2 的 z 坐标
    
    # 检测吸积盘穿越事件
    # print("Calculating light curve...")
    for i in range(len(sol.t)):
        state = [r_x[i], r_y[i], r_z[i], v_x[i], v_y[i], v_z[i]]
        check_disk_crossing(sol.t[i], state)
    
    # 绘制结果
    if plot_results or save_path:
        fig = plt.figure(figsize=(15, 12), constrained_layout=True)
        fig.suptitle(
            f"Binary SMBH Disk-Crossing Summary ({integrator})",
            fontsize=15,
            fontweight='bold'
        )
        
        time_unit = orbital_period
        time_label = r'time / $P_\mathrm{K}$'
        sol_time_scaled = sol.t / time_unit
        source_flare_scaled = np.asarray(source_flare_times) / time_unit
        observed_flare_scaled = np.asarray(flare_times) / time_unit
        flare_strengths_arr = np.asarray(flare_strengths)
        
        # Plot distances in units of the primary black hole Schwarzschild radius.
        r1_plot = (r1_x / R_s, r1_y / R_s, r1_z / R_s)
        r2_plot = (r2_x / R_s, r2_y / R_s, r2_z / R_s)
        z_rel_scaled = r_z / R_s
        
        # 1. 3D轨道图
        ax1 = fig.add_subplot(311, projection='3d')
        ax1.plot(*r1_plot, label='m1: secondary / disk-crossing BH',
                 linewidth=1.2, color='tab:blue')
        ax1.plot(*r2_plot, label='m2: primary SMBH / disk host',
                 linewidth=1.2, color='tab:red')
        ax1.scatter([0], [0], [0], color='black', s=45, label='center of mass')
        ax1.scatter([r1_plot[0][0]], [r1_plot[1][0]], [r1_plot[2][0]],
                    color='tab:blue', marker='o', s=28, label='m1 start')
        ax1.set_xlabel(r'$x/R_s(m_2)$')
        ax1.set_ylabel(r'$y/R_s(m_2)$')
        ax1.set_zlabel(r'$z/R_s(m_2)$')
        ax1.legend(loc='upper left', fontsize=8)
        ax1.set_title('Center-of-mass orbits')
        ax1.view_init(elev=24, azim=40)
        
        # 2. z坐标随时间变化
        ax2 = fig.add_subplot(312)
        ax2.axhspan(-disk_thickness_multiple, disk_thickness_multiple,
                    color='tab:orange', alpha=0.18,
                    label=r'disk slab: $|z| < H$')
        ax2.axhline(0, color='0.25', linewidth=0.9, linestyle='-',
                    label='disk mid-plane')
        ax2.plot(sol_time_scaled, z_rel_scaled,
                 label=r'relative height $z_1-z_2$',
                 linewidth=1.2, color='tab:blue')
        
        # Source-frame crossing times belong on the source-frame trajectory plot.
        for idx, t_src in enumerate(source_flare_scaled):
            label = 'source-frame disk entry' if idx == 0 else None
            ax2.axvline(x=t_src, color='tab:red', linestyle=':', alpha=0.75,
                        linewidth=1.0, label=label)
        ax2.set_xlabel(time_label)
        ax2.set_ylabel(r'$(z_1-z_2)/R_s(m_2)$')
        ax2.legend(loc='upper right', fontsize=8)
        ax2.grid(True, alpha=0.28)
        ax2.set_title('Disk-crossing geometry')
        
        # 3. 光变曲线
        ax3 = fig.add_subplot(313)
        ax3.plot(np.asarray(times) / time_unit, light_curve,
                 drawstyle='steps-post', color='0.55', linewidth=1.0,
                 label='source-frame sampled crossings')
        
        # Observed flare times include the light-travel-time correction.
        if observed_flare_scaled.size:
            ax3.vlines(observed_flare_scaled, 0, flare_strengths_arr,
                       color='tab:red', linewidth=1.4,
                       label='observed flare time')
            ax3.scatter(observed_flare_scaled, flare_strengths_arr,
                        color='tab:red', s=28, zorder=3)
            for i, (t_obs, strength) in enumerate(zip(observed_flare_scaled, flare_strengths_arr), start=1):
                ax3.annotate(f'{i}', xy=(t_obs, strength),
                             xytext=(0, 6), textcoords='offset points',
                             ha='center', va='bottom', fontsize=8,
                             color='tab:red')
            
        ax3.set_xlabel(time_label)
        ax3.set_ylabel('normalized flare amplitude')
        ax3.set_ylim(-0.05, 1.25 if not flare_strengths else max(flare_strengths) * 1.35)
        ax3.legend(loc='upper right', fontsize=8)
        ax3.grid(True, alpha=0.28)
        ax3.set_title('Toy light curve and observed flare numbering')
        
        parameter_text = (
            rf'$m_2={m2_solar:.2g}\,M_\odot$' '\n'
            rf'$q=m_1/m_2={q:.3g}$' '\n'
            rf'$R_s=2Gm_2/c^2$' '\n'
            rf'$p={p_multiple:g}\,R_s,\ e={e:.3g}$' '\n'
            rf'$i={np.degrees(inclination):.1f}^\circ,\ H={disk_thickness_multiple:g}\,R_s$' '\n'
            rf'$P_K={orbital_period:.3e}\ \mathrm{{s}}$'
        )
        ax1.text2D(0.72, 0.05, parameter_text, transform=ax1.transAxes,
                   fontsize=8.5, va='bottom',
                   bbox=dict(boxstyle='round,pad=0.35',
                             facecolor='white', edgecolor='0.75', alpha=0.9))
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        if plot_results:
            plt.show()
        else:
            plt.close(fig)
    
    return flare_times


if __name__ == "__main__":

    flare_times = simulate_binary_flares(
        
        # Mass parameters: m2 is the primary SMBH; q = m1/m2.
        m2_solar=1e6,
        q=0.01,
        
        # Integration time in units of the initial Kepler period.
        t_max_multiple=20,
        
        # Initial orbital parameters. p is in units of R_s(m2).
        p_multiple=20,
        e=0.3,
        inclination=np.pi/3,
        Omega=np.pi/3,
        omega=np.pi/4,
        f0=np.pi/4,
        
        # Line-of-sight direction.
        theta=np.pi/2,
        phi=np.pi/4,
        
        # Accretion disk half-thickness in units of R_s(m2).
        disk_thickness_multiple=1,
        
        # Method: 'PN25' or 'Newtonian'.
        integrator='PN25',
        
        rtol=1e-20,
        atol=1e-20,
        plot_results=True,
        save_path=None
    
    )
    
    
    print(f"\n detected {len(flare_times)} flare events:")
    for i, t in enumerate(flare_times):
        print(f"flare {i+1}: time = {t:.2f} s")
