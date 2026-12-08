import pandas as pd
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from joblib import Parallel, delayed
import warnings
warnings.filterwarnings("ignore")

BASE_CALENDAR_AGE = 55.0

# ========== 全局超参数（已放宽） ==========
MAX_RE_THRESHOLD = 60.0
N_RESTART = 5
STABLE_REL_TOL = 0.50

BOUNDS_FULL = [
    (1e-6, 2.0), (1e-6, 0.05), (10.0, 120.0),
    (1e-6, 2.0), (1e-6, 2.0), (1e-6, 10.0),
    (1e-8, 1e-2), (1e-6, 0.5), (1e-6, 2.0),
    (5.0, 200.0), (2.0, 100.0)
]

X0_MIN, X0_MAX = 10.0, 120.0
Y0_MIN, Y0_MAX = 5.0, 200.0
Z0_MIN, Z0_MAX = 2.0, 100.0

BOUND_EPS_FRAC = 0.10
MAX_OSC_X = 5
MAX_OSC_Y = 10
MAX_OSC_Z = 10
DELTA_Z_THRESH = 10.0
DELTA_X_THRESH = 2.0
# ========================================


def ode_system(t, state, params):
    a0,a1,x0_55, b0,b1,b2,b3,e,c1,y0_55,z0_55 = params
    x,y,z = state
    dxdt = x * (a0 - a1 * x)
    term_interact = b3 * x * y * z + (b2 * y * z)/(1 + e * y)
    dydt = y*(b0 - b1*y) - term_interact
    dzdt = -c1 * z + term_interact
    return [dxdt, dydt, dzdt]


def loss_x(sub_params, t_obs, x_obs):
    a0,a1,x0_55 = sub_params
    sol = solve_ivp(lambda t,x: x*(a0-a1*x),
                    t_span=(0.0, 45.0), y0=[x0_55], t_eval=t_obs,
                    method="RK45", rtol=1e-4, atol=1e-6)
    if not sol.success or np.any(np.isnan(sol.y[0])):
        return 1e12
    return np.mean((sol.y[0] - x_obs)**2)


def step1_fit_x(t_obs, x_obs):
    bounds_x = [(1e-6, 2.0), (1e-6, 0.05), (10.0, 120.0)]
    init_guesses = [[0.08,0.0015,40.0],[0.12,0.0020,60.0],[0.06,0.0010,30.0]]
    best_loss, best_res = np.inf, None
    for guess in init_guesses:
        res = minimize(loss_x, guess, args=(t_obs,x_obs),
                       method="L-BFGS-B", bounds=bounds_x, options={"maxiter":250})
        if res.fun < best_loss:
            best_loss, best_res = res.fun, res
    a0,a1,x0 = best_res.x
    return {"a0":a0,"a1":a1,"x0_55":x0,"loss":best_loss}


def loss_yz(sub_params_yz, t_obs, y_obs, z_obs, fixed_x_params):
    a0,a1,x0_55 = fixed_x_params
    b0,b1,b2,b3,e,c1,y0_55,z0_55 = sub_params_yz
    params_full = [a0,a1,x0_55,b0,b1,b2,b3,e,c1,y0_55,z0_55]
    sol = solve_ivp(lambda t,s: ode_system(t,s,params_full),
                    t_span=(0.0,45.0), y0=[x0_55,y0_55,z0_55], t_eval=t_obs,
                    method="RK45", rtol=1e-4, atol=1e-6)
    if not sol.success or np.any(np.isnan(sol.y[1]) | np.isnan(sol.y[2])):
        return 1e12
    return np.mean((sol.y[1]-y_obs)**2)+np.mean((sol.y[2]-z_obs)**2)


def step2_fit_yz(t_obs,y_obs,z_obs, fixed_x_params):
    bounds_yz = [(1e-6,2.0),(1e-6,2.0),(1e-6,10.0),(1e-8,1e-2),
                 (1e-6,0.5),(1e-6,2.0),(5.0,200.0),(2.0,100.0)]
    init_guesses = [[0.1,0.001,0.5,1e-6,1e-3,0.1,30.0,15.0],
                    [0.3,0.005,1.0,1e-5,5e-3,0.3,50.0,25.0]]
    best_loss, best_res = np.inf, None
    for guess in init_guesses:
        res = minimize(loss_yz, guess, args=(t_obs,y_obs,z_obs,fixed_x_params),
                       method="L-BFGS-B", bounds=bounds_yz, options={"maxiter":300})
        if res.fun < best_loss:
            best_loss, best_res = res.fun, res
    b0,b1,b2,b3,e,c1,y0,z0 = best_res.x
    return {"b0":b0,"b1":b1,"b2":b2,"b3":b3,"e":e,"c1":c1,
            "y0_55":y0,"z0_55":z0,"loss":best_loss}


def loss_global_joint(theta, t_obs, x_obs, y_obs, z_obs):
    a0,a1,x0_55,b0,b1,b2,b3,e,c1,y0_55,z0_55 = theta
    sol = solve_ivp(lambda t,s: ode_system(t,s,theta),
                    t_span=(0.0,45.0), y0=[x0_55,y0_55,z0_55], t_eval=t_obs,
                    method="Radau", rtol=5e-4, atol=1e-5)
    if not sol.success or np.any(np.isnan(sol.y)):
        return 1e12
    x_pred,y_pred,z_pred = sol.y
    return (np.mean((x_pred-x_obs)**2)+np.mean((y_pred-y_obs)**2)+np.mean((z_pred-z_obs)**2))


def step3_global_refinement(theta_seq, t_obs, x_obs, y_obs, z_obs):
    res = minimize(loss_global_joint, theta_seq,
                   args=(t_obs,x_obs,y_obs,z_obs),
                   method="L-BFGS-B", bounds=BOUNDS_FULL,
                   options={"maxiter":120,"ftol":1e-6,"gtol":1e-5,"maxfun":800})
    rel_change = np.max(np.abs(res.x - theta_seq) / (np.abs(theta_seq)+1e-8))
    return res.x, res.fun, res.success, rel_change


def compute_reconstruction_re(t_obs, x_obs, y_obs, z_obs, full_param):
    x0_55,y0_55,z0_55 = full_param[2],full_param[-2],full_param[-1]
    sol = solve_ivp(lambda t,s: ode_system(t,s,full_param),
                    t_span=(0.0,45.0), y0=[x0_55,y0_55,z0_55], t_eval=t_obs,
                    method="RK45", rtol=1e-4, atol=1e-6)
    if not sol.success:
        return np.nan,np.nan,np.nan
    def re_calc(obs,pred):
        mask = np.abs(obs)>1e-6
        if np.sum(mask)==0: return np.inf
        return np.mean(np.abs(pred[mask]-obs[mask])/np.abs(obs[mask]))*100
    return re_calc(x_obs,sol.y[0]), re_calc(y_obs,sol.y[1]), re_calc(z_obs,sol.y[2])


# ========== 生物学校验 ==========
def check_param_not_near_bound(theta, bounds_full, eps_frac=0.10):
    for idx,v in enumerate(theta):
        lb,ub = bounds_full[idx]
        span = ub-lb
        if span<1e-12: return False
        if (v-lb)<eps_frac*span or (ub-v)<eps_frac*span:
            return False
    return True


def simulate_full_trajectory(full_param, t_end=45.0, n_grid=200):
    x0_55,y0_55,z0_55 = full_param[2],full_param[9],full_param[10]
    t_dense = np.linspace(0.0,t_end,n_grid)
    sol = solve_ivp(lambda t,s: ode_system(t,s,full_param),
                    t_span=(0.0,t_end), y0=[x0_55,y0_55,z0_55], t_eval=t_dense,
                    method="RK45", rtol=1e-4, atol=1e-6)
    if not sol.success: return None,None,None,None
    return sol.t, sol.y[0], sol.y[1], sol.y[2]


def biological_plausibility_check(full_param):
    info = {}
    t_arr,x_arr,y_arr,z_arr = simulate_full_trajectory(full_param)
    if t_arr is None:
        info["sim_success"]=False
        return False,info
    info["sim_success"]=True
    info["nonneg_x"]=np.all(x_arr>=-1e-6)
    info["nonneg_y"]=np.all(y_arr>=-1e-6)
    info["nonneg_z"]=np.all(z_arr>=-1e-6)

    def count_oscillation(sig):
        d=np.diff(sig); sign=np.sign(d)
        return np.sum(np.diff(sign)!=0)
    info["osc_x"]=count_oscillation(x_arr)
    info["osc_y"]=count_oscillation(y_arr)
    info["osc_z"]=count_oscillation(z_arr)
    info["no_osc"]=(info["osc_x"]<=MAX_OSC_X and info["osc_y"]<=MAX_OSC_Y and info["osc_z"]<=MAX_OSC_Z)

    mid=len(t_arr)//2
    delta_z=np.mean(z_arr[mid:])-np.mean(z_arr[:mid])
    delta_x=np.mean(x_arr[mid:])-np.mean(x_arr[:mid])
    info["patho_sequence"]=not ((delta_z>DELTA_Z_THRESH) and (delta_x<DELTA_X_THRESH))

    # 致命条件：仿真失败 或 出现负浓度 → 直接不可用
    fatal = (not info["sim_success"]) or (not info["nonneg_x"]) or (not info["nonneg_y"]) or (not info["nonneg_z"])
    # 非致命：震荡、病理时序 → 仅标记
    info["fatal"]=fatal
    return (not fatal), info


def fit_one_trial(t_obs, x_obs, y_obs, z_obs):
    try:
        rx = step1_fit_x(t_obs, x_obs)
        fixed_x = (rx["a0"],rx["a1"],rx["x0_55"])
        ryz = step2_fit_yz(t_obs,y_obs,z_obs,fixed_x)
        theta_seq = np.array([rx["a0"],rx["a1"],rx["x0_55"],
                              ryz["b0"],ryz["b1"],ryz["b2"],ryz["b3"],
                              ryz["e"],ryz["c1"],ryz["y0_55"],ryz["z0_55"]])
        loss_seq = rx["loss"]+ryz["loss"]
        theta_global,loss_global,converged,rel_change = step3_global_refinement(
            theta_seq,t_obs,x_obs,y_obs,z_obs)
        re_x,re_y,re_z = compute_reconstruction_re(t_obs,x_obs,y_obs,z_obs,theta_global)
        return {"theta_global":theta_global,"re_x":re_x,"re_y":re_y,"re_z":re_z,
                "loss_seq":loss_seq,"loss_global":loss_global,
                "global_converged":converged,"rel_change":rel_change}
    except Exception:
        return None


def fit_single_rid(rid, df):
    """
    返回 (result_dict, filter_reason)
    result_dict=None 表示被硬过滤丢弃，filter_reason 记录原因
    result_dict非None 表示进入relaxed集合（可能带非致命flag）
    """
    try:
        sub_df = df[df["RID"]==rid].copy().sort_values("time").reset_index(drop=True)
        baseline_age = sub_df["AGE"].values
        follow_month = sub_df["time"].values
        x_obs = sub_df["ABETA"].values
        y_obs = sub_df["TAU"].values
        z_obs = sub_df["PTAU"].values
        t_obs = baseline_age + follow_month/12.0 - BASE_CALENDAR_AGE

        if len(t_obs)<2: return None,"too_few_points"
        if np.min(t_obs)<0: return None,"negative_t_ode"

        trial_list=[]
        for _ in range(N_RESTART):
            tr=fit_one_trial(t_obs,x_obs,y_obs,z_obs)
            if tr is not None: trial_list.append(tr)
        if len(trial_list)==0: return None,"all_trials_failed"

        re_sum=np.array([t["re_x"]+t["re_y"]+t["re_z"] for t in trial_list])
        best=trial_list[np.nanargmin(re_sum)]
        theta_global=best["theta_global"]
        re_x,re_y,re_z=best["re_x"],best["re_y"],best["re_z"]

        # ===== 第一层：数值拟合（硬过滤）=====
        if np.isnan(re_x) or np.isnan(re_y) or np.isnan(re_z):
            return None,"re_nan"
        if re_x>=MAX_RE_THRESHOLD or re_y>=MAX_RE_THRESHOLD or re_z>=MAX_RE_THRESHOLD:
            return None,"re_too_high"

        # 多次重启稳定性（硬过滤，但阈值已放宽到0.5）
        stable_flag=True
        for tr in trial_list:
            rel_err=np.abs(tr["theta_global"]-theta_global)/(np.abs(theta_global)+1e-8)
            if np.max(rel_err)>STABLE_REL_TOL:
                stable_flag=False; break
        if not stable_flag: return None,"unstable_restart"

        # ===== 第二层：参数边界（硬过滤：55岁初值越界；非致命：贴边界仅标记）=====
        x0_55,y0_55,z0_55=theta_global[2],theta_global[9],theta_global[10]
        if not(X0_MIN<x0_55<X0_MAX) or not(Y0_MIN<y0_55<Y0_MAX) or not(Z0_MIN<z0_55<Z0_MAX):
            return None,"init_out_of_range"
        param_not_bound = check_param_not_near_bound(theta_global,BOUNDS_FULL,BOUND_EPS_FRAC)

        # ===== 第三层：生物学校验（致命硬过滤，非致命标记）=====
        bio_ok,bio_info = biological_plausibility_check(theta_global)
        if not bio_ok:  # fatal=True
            return None,"bio_fatal"

        # ===== 通过致命过滤，构建输出（带非致命flag）=====
        result = {
            "RID":rid,
            "a0":theta_global[0],"a1":theta_global[1],"x0_55":theta_global[2],
            "b0":theta_global[3],"b1":theta_global[4],"b2":theta_global[5],"b3":theta_global[6],
            "e":theta_global[7],"c1":theta_global[8],"y0_55":theta_global[9],"z0_55":theta_global[10],
            "re_x_scipy":re_x,"re_y_scipy":re_y,"re_z_scipy":re_z,
            "loss_seq":best["loss_seq"],"loss_global":best["loss_global"],
            "global_converged":best["global_converged"],"rel_change":best["rel_change"],
            # 非致命flag列
            "flag_param_near_bound": int(not param_not_bound),
            "flag_no_osc": int(bio_info["no_osc"]),
            "flag_patho_seq": int(bio_info["patho_sequence"]),
            "osc_x":bio_info["osc_x"],"osc_y":bio_info["osc_y"],"osc_z":bio_info["osc_z"],
        }
        return result,"pass"
    except Exception as e:
        return None,f"exception:{str(e)[:50]}"


if __name__=="__main__":
    df = pd.read_csv("CSF Biomarker_update_more2.csv")
    df = df.dropna(subset=["AGE","time","ABETA","TAU","PTAU","DX_bl","RID"])
    total = len(df["RID"].unique())
    print(f"原始总RID: {total}")

    results = Parallel(n_jobs=8, verbose=10)(
        delayed(fit_single_rid)(rid,df) for rid in df["RID"].unique()
    )

    # 统计过滤原因
    from collections import Counter
    reason_counter = Counter()
    passed_list = []
    for res,reason in results:
        reason_counter[reason]+=1
        if res is not None:
            passed_list.append(res)

    df_relaxed = pd.DataFrame(passed_list)
    df_relaxed.to_csv("sequential_global_relaxed.csv", index=False)

    # strict子集：非致命flag全部通过
    if len(df_relaxed)>0:
        df_strict = df_relaxed[
            (df_relaxed["flag_param_near_bound"]==0) &
            (df_relaxed["flag_no_osc"]==1) &
            (df_relaxed["flag_patho_seq"]==1)
        ].copy()
        df_strict.to_csv("sequential_global_strict.csv", index=False)
    else:
        df_strict = pd.DataFrame()

    print("="*60)
    print("【过滤原因统计】")
    for reason,cnt in reason_counter.most_common():
        print(f"  {reason:30s}: {cnt}")
    print("="*60)
    print(f"原始RID: {total}")
    print(f"relaxed集合（仅致命过滤）: {len(df_relaxed)}")
    print(f"strict集合（全部条件通过）: {len(df_strict)}")
    print("输出文件：")
    print("  sequential_global_relaxed.csv  → 送入PINN训练（带flag标记）")
    print("  sequential_global_strict.csv   → 高置信子集（反事实/群体分析）")
