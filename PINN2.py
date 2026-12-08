import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import warnings
import os

print(torch.__version__)
print(torch.cuda.is_available())

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")

# ===================== GPU设备配置 =====================
device = torch.device("cpu")
print(f"Using device: {device}")

BASE_AGE_ODE_ZERO = 50.0
T_LOW = 0.0
T_HIGH = 50.0


def calc_re(y_obs, y_pred):
    """计算相对误差 RE(%)，观测点"""
    y_obs = np.asarray(y_obs, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    mask = np.abs(y_obs) > 1e-6
    if np.sum(mask) == 0:
        return 0.0
    re = np.mean(np.abs(y_pred[mask] - y_obs[mask]) / np.abs(y_obs[mask])) * 100
    return re


def ode_system_torch(t, state, params):
    a0, a1, b0, b1, b2, b3, e, c1 = params
    x, y, z = state
    dxdt = x * (a0 - a1 * x)
    term_interact = b3 * x * y * z + (b2 * y * z) / (1.0 + e * y)
    dydt = y * (b0 - b1 * y) - term_interact
    dzdt = -c1 * z + term_interact
    return dxdt, dydt, dzdt


class CSF_PINN(nn.Module):
    def __init__(self, param_init):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 3)
        )
        self.ode_params = nn.Parameter(torch.tensor(param_init, dtype=torch.float32))

    def forward(self, t):
        return self.net(t)


def pinn_total_loss(model,
                    t_obs_tensor, x_obs, y_obs, z_obs,
                    t0_tensor, ic_x0, ic_y0, ic_z0,
                    lam_data=1.0, lam_phys=22.0, lam_ic=10.0, lam_param_reg=1e-4,
                    n_collocation=800):
    # 数据损失：拟合观测红点
    t_obs_tensor.requires_grad_(True)
    pred_obs = model(t_obs_tensor)
    x_pred, y_pred, z_pred = pred_obs[:, 0], pred_obs[:, 1], pred_obs[:, 2]
    loss_data = torch.mean((x_pred - x_obs) ** 2 + (y_pred - y_obs) ** 2 + (z_pred - z_obs) ** 2)

    # IC初值损失 t=0 对应55岁，加大权重
    pred_t0 = model(t0_tensor)
    x0_net, y0_net, z0_net = pred_t0[0, 0], pred_t0[0, 1], pred_t0[0, 2]
    loss_ic = (x0_net - ic_x0) ** 2 + (y0_net - ic_y0) ** 2 + (z0_net - ic_z0) ** 2

    # ==========【网格+随机混合采样，解决首尾震荡的核心】==========
    n_grid = int(n_collocation * 0.45)
    n_rand = n_collocation - n_grid
    # 网格点均匀铺满0~45（55‑100岁），保证55‑68、80‑100一定有配置点
    t_grid = torch.linspace(T_LOW, T_HIGH, n_grid).to(device)
    t_rand = torch.FloatTensor(n_rand).uniform_(T_LOW, T_HIGH).to(device)
    t_colloc = torch.cat([t_grid, t_rand]).unsqueeze(-1)
    t_colloc.requires_grad_(True)
    # ============================================================

    pred_colloc = model(t_colloc)
    xc, yc, zc = pred_colloc[:, 0], pred_colloc[:, 1], pred_colloc[:, 2]

    # autograd求导
    dxdt = torch.autograd.grad(xc.sum(), t_colloc, create_graph=True)[0].squeeze()
    dydt = torch.autograd.grad(yc.sum(), t_colloc, create_graph=True)[0].squeeze()
    dzdt = torch.autograd.grad(zc.sum(), t_colloc, create_graph=True)[0].squeeze()

    dx_true, dy_true, dz_true = ode_system_torch(t_colloc, (xc, yc, zc), model.ode_params)
    loss_phys = torch.mean((dxdt - dx_true) ** 2 + (dydt - dy_true) ** 2 + (dzdt - dz_true) ** 2)

    loss_reg = lam_param_reg * torch.sum(model.ode_params ** 2)
    # 软约束惩罚：输出不能为负，抑制向下波动
    neg_penalty = torch.mean(torch.relu(-pred_colloc))

    total_loss = lam_data * loss_data + lam_phys * loss_phys + lam_ic * loss_ic + loss_reg + 12.0 * neg_penalty
    return total_loss, loss_data, loss_phys, loss_ic


def train_single_rid_pinn(sub_df, init_row,
                           norm_x, norm_y, norm_z, denorm_func,
                           epochs=20000, lr=3e-4, patience=2000,
                           lam_data=1.0, lam_phys=5.0, lam_ic=5.0,
                           n_collocation=100):
    calendar_age_obs = sub_df["AGE"].values + sub_df["time"].values / 12.0
    # calendar_age_obs = sub_df["AGE"].values + sub_df["time"].values / 52.0
    t_ode_obs = calendar_age_obs - BASE_AGE_ODE_ZERO

    x_obs_raw = sub_df["ABETA"].values
    y_obs_raw = sub_df["TAU"].values
    z_obs_raw = sub_df["PTAU"].values

    a0_init = init_row["a0"]
    a1_init = init_row["a1"]
    x0_55_scipy = init_row["x0_55"]
    b0_init = init_row["b0"]
    b1_init = init_row["b1"]
    b2_init = init_row["b2"]
    b3_init = init_row["b3"]
    e_init = init_row["e"]
    c1_init = init_row["c1"]
    y0_55_scipy = init_row["y0_55"]
    z0_55_scipy = init_row["z0_55"]

    ode_param_list = [a0_init, a1_init, b0_init, b1_init, b2_init, b3_init, e_init, c1_init]

    # 全局归一化
    x_obs_norm = norm_x(x_obs_raw)
    y_obs_norm = norm_y(y_obs_raw)
    z_obs_norm = norm_z(z_obs_raw)
    x0_norm = norm_x(x0_55_scipy)
    y0_norm = norm_y(y0_55_scipy)
    z0_norm = norm_z(z0_55_scipy)

    # =========全部张量迁移到device=========
    t_obs_torch = torch.tensor(t_ode_obs.reshape(-1, 1), dtype=torch.float32).to(device)
    x_t = torch.tensor(x_obs_norm, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_obs_norm, dtype=torch.float32).to(device)
    z_t = torch.tensor(z_obs_norm, dtype=torch.float32).to(device)

    t0_torch = torch.tensor([[0.0]], dtype=torch.float32, requires_grad=True).to(device)

    model = CSF_PINN(param_init=ode_param_list)
    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)

    best_loss = float("inf")
    best_state = None
    wait = 0

    for ep in range(epochs):
        opt.zero_grad()
        total, Ld, Lp, Lic = pinn_total_loss(
            model, t_obs_torch, x_t, y_t, z_t, t0_torch,
            x0_norm, y0_norm, z0_norm,
            lam_data=lam_data, lam_phys=lam_phys, lam_ic=lam_ic,
            n_collocation=n_collocation
        )
        total.backward()
        opt.step()

        with torch.no_grad():
            model.ode_params.clamp_(min=1e-8, max=3.0)

        curr = total.item()
        if curr < best_loss:
            best_loss = curr
            best_state = model.state_dict().copy()
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"early‑stop ep {ep} best_loss {best_loss:.6f}")
                break
        if ep % 2000 == 0:
            print(f"ep {ep:5d} | total {total.item():.6f} | Ld {Ld.item():.4f} | Lp {Lp.item():.4f} | Lic {Lic.item():.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    final_ode_params = model.ode_params.detach().cpu().numpy()

    # ========= 取出PINN网络学到的t=0(55岁)初值 =========
    with torch.no_grad():
        pred_t0_norm = model(t0_torch)
    x0_pinn_arr, y0_pinn_arr, z0_pinn_arr = denorm_func(pred_t0_norm.detach().cpu().numpy())
    x0_55_pinn = float(x0_pinn_arr[0])
    y0_55_pinn = float(y0_pinn_arr[0])
    z0_55_pinn = float(z0_pinn_arr[0])

    # 稠密预测曲线
    t_dense_ode = np.linspace(T_LOW, T_HIGH, 150)
    t_dense_tensor = torch.tensor(t_dense_ode.reshape(-1, 1), dtype=torch.float32).to(device)
    with torch.no_grad():
        pred_dense = model(t_dense_tensor)
    x_pred_dense, y_pred_dense, z_pred_dense = denorm_func(pred_dense.detach().cpu().numpy())
    age_dense = BASE_AGE_ODE_ZERO + t_dense_ode

    # 观测点预测，算RE
    with torch.no_grad():
        pred_at_obs = model(t_obs_torch)
    x_pred_obs, y_pred_obs, z_pred_obs = denorm_func(pred_at_obs.detach().cpu().numpy())

    return model, final_ode_params, \
           calendar_age_obs, age_dense, \
           x_obs_raw, y_obs_raw, z_obs_raw, \
           x_pred_dense, y_pred_dense, z_pred_dense, \
           x_pred_obs, y_pred_obs, z_pred_obs, \
           x0_55_scipy, y0_55_scipy, z0_55_scipy, \
           x0_55_pinn, y0_55_pinn, z0_55_pinn


def plot_one_patient_re(age_obs, x_obs, y_obs, z_obs,
                        age_dense, x_pred_dense, y_pred_dense, z_pred_dense,
                        x_pred_obs, y_pred_obs, z_pred_obs,
                        rid, group_label, save_path=None):
    re_a = calc_re(x_obs, x_pred_obs)
    re_p = calc_re(z_obs, z_pred_obs)
    re_o = calc_re(y_obs, y_pred_obs)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=300)
    fig.suptitle(f"RID:{rid}  |  Group:{group_label}", fontsize=15, y=0.98)

    # -------- 子图0：Aβ --------
    axes[0].plot(age_dense, x_pred_dense, "b-", lw=2)
    axes[0].scatter(age_obs, x_obs, c="r", s=30, zorder=10)
    axes[0].set_title(r"A$_\beta$", fontsize=16)
    axes[0].set_xlim(55, 100)
    axes[0].set_ylim(0, 400)
    axes[0].text(0.05, 0.95, f"RE={re_a:.2f}%", transform=axes[0].transAxes,
                 fontsize=15, ha="left", va="top")
    axes[0].set_xlabel("Age", fontsize=16)

    # -------- 子图1：y → total‑Tau τₒ --------
    axes[1].plot(age_dense, y_pred_dense, "b-", lw=2)
    axes[1].scatter(age_obs, y_obs, c="r", s=30, zorder=10)
    axes[1].set_title(r"$\tau_o$", fontsize=16)
    axes[1].set_xlim(55, 100)
    axes[1].set_ylim(0, 400)
    axes[1].text(0.05, 0.95, f"RE={re_o:.2f}%", transform=axes[1].transAxes,
                 fontsize=15, ha="left", va="top")
    axes[1].set_xlabel("Age", fontsize=15)

    # -------- 子图2：z → p‑Tau τₚ --------
    axes[2].plot(age_dense, z_pred_dense, "b-", lw=2)
    axes[2].scatter(age_obs, z_obs, c="r", s=30, zorder=10)
    axes[2].set_title(r"$\tau_p$", fontsize=15)
    axes[2].set_xlim(55, 100)
    axes[2].set_ylim(0, 150)
    axes[2].text(0.05, 0.95, f"RE={re_p:.2f}%", transform=axes[2].transAxes,
                 fontsize=15, ha="left", va="top")
    axes[2].set_xlabel("Age", fontsize=15)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return re_a, re_p, re_o


if __name__ == "__main__":
    df_raw = pd.read_csv("CSF Biomarker_update_more2.csv")
    df_init = pd.read_csv("merged_params_dxbl_grouped.csv")

    # 全局归一化统计
    GLOBAL_XMIN, GLOBAL_XMAX = df_raw["ABETA"].min(), df_raw["ABETA"].max()
    GLOBAL_YMIN, GLOBAL_YMAX = df_raw["TAU"].min(), df_raw["TAU"].max()
    GLOBAL_ZMIN, GLOBAL_ZMAX = df_raw["PTAU"].min(), df_raw["PTAU"].max()

    def norm_global_x(v):
        return (np.array(v) - GLOBAL_XMIN) / (GLOBAL_XMAX - GLOBAL_XMIN + 1e-8)

    def norm_global_y(v):
        return (np.array(v) - GLOBAL_YMIN) / (GLOBAL_YMAX - GLOBAL_YMIN + 1e-8)

    def norm_global_z(v):
        return (np.array(v) - GLOBAL_ZMIN) / (GLOBAL_ZMAX - GLOBAL_ZMIN + 1e-8)

    def denorm_global(pred_arr):
        x = pred_arr[:, 0] * (GLOBAL_XMAX - GLOBAL_XMIN) + GLOBAL_XMIN
        y = pred_arr[:, 1] * (GLOBAL_YMAX - GLOBAL_YMIN) + GLOBAL_YMIN
        z = pred_arr[:, 2] * (GLOBAL_ZMAX - GLOBAL_ZMIN) + GLOBAL_ZMIN
        return x, y, z

    target_groups = ["CN", "EMCI", "LMCI", "AD"]
    # 安全获取每个组RID，不依赖df_init的Group列
    df_raw_rid_dx = df_raw[["RID", "DX_bl"]].drop_duplicates(subset=["RID"])
    group_rid_dict = {}
    for g in target_groups:
        valid_rid = df_raw_rid_dx[df_raw_rid_dx["DX_bl"] == g]["RID"].unique()
        # 再和df_init取交集：必须同时存在于merged_params_dxbl_grouped.csv
        init_rid_set = set(df_init["RID"].unique())
        final_rid = [rid for rid in valid_rid if rid in init_rid_set]
        group_rid_dict[g] = final_rid
        print(f"【{g}】组可拟合RID数量：{len(final_rid)}")

    out_records = []
    group_records = {g: [] for g in target_groups}

    for group in target_groups:
        group_rids = [31, 35, 40, 47, 89, 96, 106, 123, 173, 223, 232, 259, 260, 272,
                      327, 352, 403, 454, 472, 479, 519, 520, 534, 555, 559, 637, 672,
                      677, 685, 686, 717, 726, 778, 896, 984, 1016, 1063, 1169, 1200,
                      1206, 4050, 4278, 4427, 4616,
                      2068, 2123, 2225, 2239, 2304, 4678, 4898, 4919,
                      4, 102, 112, 188, 222, 256, 269, 314, 344, 376, 448, 481, 505, 566,
                      567, 604, 668, 723, 729, 746, 835, 906, 925, 932, 941, 950, 1034,
                      1045, 1046, 1117, 1130, 1140, 1183, 1187, 1224, 1247, 1260, 1268,
                      1321, 1352, 1394, 1419, 1421, 4229, 4653, 4746,
                      374, 400, 577, 724, 803, 850, 1081, 1082, 1171, 1209, 1262, 1281, 1296
                      ]
        if len(group_rids) == 0:
            print(f"\n===== 【{group}】组无有效RID，跳过 =====")
            continue
        print(f"\n\n===== 开始训练【{group}】组，共{len(group_rids)}个RID =====")

        for rid in group_rids:
            print("\n====== Training RID =", rid, "======")
            sub_df = df_raw[df_raw["RID"] == rid].copy()
            init_row = df_init[df_init["RID"] == rid].iloc[0]
            group_label = sub_df["DX_bl"].iloc[0]

            model, final_p, \
            calendar_age_obs, age_dense, \
            x_obs_raw, y_obs_raw, z_obs_raw, \
            x_pred_dense, y_pred_dense, z_pred_dense, \
            x_pred_obs, y_pred_obs, z_pred_obs, \
            x0_55_scipy, y0_55_scipy, z0_55_scipy, \
            x0_55_pinn, y0_55_pinn, z0_55_pinn = train_single_rid_pinn(
                sub_df, init_row,
                norm_global_x, norm_global_y, norm_global_z, denorm_global,
                epochs=20000, lr=1e-3, patience=10000,
                lam_data=1.0, lam_phys=20.0, lam_ic=1.0, n_collocation=800
            )

            print(f"RID {rid} | scipy‑55y: x0={x0_55_scipy:.2f}, y0={y0_55_scipy:.2f}, z0={z0_55_scipy:.2f}")
            print(f"RID {rid} | PINN‑55y: x0={x0_55_pinn:.2f}, y0={y0_55_pinn:.2f}, z0={z0_55_pinn:.2f}")
            print(f"RID {rid} | PINN‑ODE‑params: {np.round(final_p, 4)}")

            # ============ 提取指定年龄预测点 ============
            def get_age_point(model_in, age):
                t_ode = age - BASE_AGE_ODE_ZERO
                t_tensor = torch.tensor([[t_ode]], dtype=torch.float32).to(device)
                with torch.no_grad():
                    pred_norm = model_in(t_tensor).detach().cpu().numpy()
                xr, yr, zr = denorm_global(pred_norm)
                return float(xr[0]), float(yr[0]), float(zr[0])


            # ============ 【修改】取该受试者第一个观测年龄，向前回溯5/10/15年 ============
            first_age = calendar_age_obs[0]
            age_m5 = first_age - 5.0
            age_m10 = first_age - 10.0
            age_m15 = first_age - 15.0

            # 获取回溯年龄点的原始raw值
            x_m5, y_m5, z_m5 = get_age_point(model, age_m5)
            x_m10, y_m10, z_m10 = get_age_point(model, age_m10)
            x_m15, y_m15, z_m15 = get_age_point(model, age_m15)

            # 计算归一化值（复用全局归一化函数）
            x_m5_norm = float(norm_global_x(np.array([x_m5]))[0])
            y_m5_norm = float(norm_global_y(np.array([y_m5]))[0])
            z_m5_norm = float(norm_global_z(np.array([z_m5]))[0])

            x_m10_norm = float(norm_global_x(np.array([x_m10]))[0])
            y_m10_norm = float(norm_global_y(np.array([y_m10]))[0])
            z_m10_norm = float(norm_global_z(np.array([z_m10]))[0])

            x_m15_norm = float(norm_global_x(np.array([x_m15]))[0])
            y_m15_norm = float(norm_global_y(np.array([y_m15]))[0])
            z_m15_norm = float(norm_global_z(np.array([z_m15]))[0])

            print(f"RID {rid} | First_age={first_age:.2f}")
            print(f"RID {rid} | -5y({age_m5:.2f}): x={x_m5:.2f}, y={y_m5:.2f}, z={z_m5:.2f}")
            print(f"RID {rid} | -10y({age_m10:.2f}): x={x_m10:.2f}, y={y_m10:.2f}, z={z_m10:.2f}")
            print(f"RID {rid} | -15y({age_m15:.2f}): x={x_m15:.2f}, y={y_m15:.2f}, z={z_m15:.2f}")

            img_path = f"./result_figure/patient_{group_label}_RID_{rid}.png"
            re_a, re_p, re_o = plot_one_patient_re(
                age_obs=calendar_age_obs,
                x_obs=x_obs_raw, y_obs=y_obs_raw, z_obs=z_obs_raw,
                age_dense=age_dense,
                x_pred_dense=x_pred_dense, y_pred_dense=y_pred_dense, z_pred_dense=z_pred_dense,
                x_pred_obs=x_pred_obs, y_pred_obs=y_pred_obs, z_pred_obs=z_pred_obs,
                rid=rid, group_label=group_label, save_path=img_path
            )

            dx_rel = abs(x0_55_pinn - x0_55_scipy) / (abs(x0_55_scipy) + 1e-6)
            dy_rel = abs(y0_55_pinn - y0_55_scipy) / (abs(y0_55_scipy) + 1e-6)
            dz_rel = abs(z0_55_pinn - z0_55_scipy) / (abs(z0_55_scipy) + 1e-6)

            # ============ rec字典更新：删除x60/x70，增加回溯年龄raw值 + 归一化值 ============
            rec = {
                "RID": rid,
                "Group": group_label,
                "first_obs_age": first_age,
                "x0_55_scipy": x0_55_scipy,
                "y0_55_scipy": y0_55_scipy,
                "z0_55_scipy": z0_55_scipy,
                "x0_55_pinn": x0_55_pinn,
                "y0_55_pinn": y0_55_pinn,
                "z0_55_pinn": z0_55_pinn,

                # 向前回溯5年 raw值
                "x_m5": x_m5, "y_m5": y_m5, "z_m5": z_m5,
                # 向前回溯10年 raw值
                "x_m10": x_m10, "y_m10": y_m10, "z_m10": z_m10,
                # 向前回溯15年 raw值
                "x_m15": x_m15, "y_m15": y_m15, "z_m15": z_m15,

                # 回溯点对应的归一化值
                "x_m5_norm": x_m5_norm, "y_m5_norm": y_m5_norm, "z_m5_norm": z_m5_norm,
                "x_m10_norm": x_m10_norm, "y_m10_norm": y_m10_norm, "z_m10_norm": z_m10_norm,
                "x_m15_norm": x_m15_norm, "y_m15_norm": y_m15_norm, "z_m15_norm": z_m15_norm,

                "dx_rel": dx_rel,
                "dy_rel": dy_rel,
                "dz_rel": dz_rel,
                "a0": final_p[0], "a1": final_p[1],
                "b0": final_p[2], "b1": final_p[3],
                "b2": final_p[4], "b3": final_p[5],
                "e": final_p[6], "c1": final_p[7],
                "RE_Abeta(%)": round(re_a, 3),
                "RE_tau_p(%)": round(re_p, 3),
                "RE_tau_o(%)": round(re_o, 3)
            }
            out_records.append(rec)
            group_records[group].append(rec)

    # -------- 保存输出 --------
    for g in target_groups:
        df_g = pd.DataFrame(group_records[g])
        out_name = f"pinn_result_final_{g}.csv"
        df_g.to_csv(out_name, index=False)
        print(f"✅ {g} 结果已保存 -> {out_name}")

    df_out = pd.DataFrame(out_records)
    df_out.to_csv("pinn_individual_result_final.csv", index=False)
    print("\n✅ 全部类别RID训练完成，总文件 pinn_individual_result_final.csv")
