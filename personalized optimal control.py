import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def ad_optimal_control_simulation_10years():%5/10year

    data = pd.read_excel('paras_pinn.xlsx', header=0)

    patient_ids   = data.iloc[:, 0].values
    params_all    = data.iloc[:, 2:10].apply(pd.to_numeric, errors='coerce').astype(float)
    initials_all  = data.iloc[:, 16:19].apply(pd.to_numeric, errors='coerce').astype(float)
    ptau_real_all = pd.to_numeric(data.iloc[:, 21], errors='coerce').values

    num_patients = len(params_all)

    fixed_params = {
        'epsilon0': 5,
        'gamma':    2,
        'alpha1':   1,
        'alpha2':   1,
    }

    years = np.linspace(0, 10, 51)%5/10year

    u_max = 4.07e-3 * 52

    # 存储
    ptau_changes     = np.zeros(num_patients)
    final_states     = np.zeros((num_patients, 3))
    all_patient_data = [None] * num_patients

    for i in range(num_patients):
        current_params = dict(fixed_params)
        current_params['a0'] = params_all.iloc[i, 0]
        current_params['a1'] = params_all.iloc[i, 1]
        current_params['b0'] = params_all.iloc[i, 2]
        current_params['b1'] = params_all.iloc[i, 3]
        current_params['b2'] = params_all.iloc[i, 4]
        current_params['b3'] = params_all.iloc[i, 5]
        current_params['c1'] = params_all.iloc[i, 6]
        current_params['e']  = params_all.iloc[i, 7]

        initial_conds = [initials_all.iloc[i, 0],
                         initials_all.iloc[i, 1],
                         initials_all.iloc[i, 2]]


        sol = solve_ivp(
            lambda t, x: state_eq(t, x, 0.0, current_params),
            [years[0], years[-1]], initial_conds,
            t_eval=years, method='RK45'
        )
        if not sol.success:
            raise RuntimeError(f'Patient {i} no-control ODE failed: {sol.message}')
        X_noctrl = sol.y.T


        u_high, X_high = improved_optimal_control(initial_conds, years, u_max, current_params)


        final_states[i, :] = X_high[-1, :]


        ptau_change_high = 100.0 * (X_high[:, 2] - X_noctrl[:, 2]) / X_noctrl[:, 2]
        ptau_changes[i]  = ptau_change_high[-1]

        all_patient_data[i] = {
            'X_noctrl':   X_noctrl,
            'X_high':     X_high,
            'u_high':     u_high,
            'patient_id': patient_ids[i],
        }

    ad2_index = None
    for idx, pid in enumerate(patient_ids):
        if pid == 'AD2':
            ad2_index = idx
            break

    if ad2_index is not None:
        selected_patient = all_patient_data[ad2_index]
        ptau_real        = ptau_real_all[ad2_index]
    else:
        raise ValueError('not found')


    plot_comparison_results(years, selected_patient, ptau_real)


    create_comparison_results_table(patient_ids, ptau_changes, final_states)



def improved_optimal_control(initial_conds, years, u_max, params):
    N = len(years)
    u = np.linspace(0, u_max, N)

    for it in range(200):
        sol = solve_ivp(
            lambda t, x: state_eq(t, x, np.interp(t, years, u), params),
            [years[0], years[-1]], initial_conds,
            t_eval=years, method='RK45'
        )
        if not sol.success:
            raise RuntimeError(f'Optimal-control forward ODE failed: {sol.message}')
        X = sol.y.T

        lam = backward_integration(years, X, u, params)

        for i in range(N):
            x = X[i, 0]
            eps = params['epsilon0'] * x * np.exp(-params['gamma'] * years[i])
            if abs(eps) < 1e-14:
                u[i] = 0.0
                continue
            u_new = lam[i, 0] * x / (2.0 * eps)
            if not np.isfinite(u_new):
                u[i] = 0.0
            else:
                u[i] = float(np.clip(u_new, 0.0, u_max))

        if it > 0 and np.max(np.abs(np.diff(u))) < 1e-6:
            break

    sol = solve_ivp(
        lambda t, x: state_eq(t, x, np.interp(t, years, u), params),
        [years[0], years[-1]], initial_conds,
        t_eval=years, method='RK45'
    )
    if not sol.success:
        raise RuntimeError(f'Optimal-control final forward ODE failed: {sol.message}')
    X = sol.y.T

    return u, X


def state_eq(t, x, u_year, params):
    A, y, z = x
    dxdt = [
        A * (params['a0'] - params['a1'] * A) - u_year * A,
        y * (params['b0'] - params['b1'] * y)
            - params['b3'] * A * y * z
            - (params['b2'] * y * z) / (1 + params['e'] * y),
        -params['c1'] * z
            + params['b3'] * A * y * z
            + (params['b2'] * y * z) / (1 + params['e'] * y)
    ]
    return dxdt


def backward_integration(t, X, u_year, params):
    N = len(t)
    lam = np.zeros((N, 3))
    lam[-1, :] = [params['alpha1'], 0.0, params['alpha2']]

    for i in range(N - 1, 0, -1):
        dt = t[i] - t[i - 1]
        x = X[i, :]
        cur_u = u_year[i]

        eps = params['epsilon0'] * x[0] * np.exp(-params['gamma'] * t[i])

        dH_dA = (
            -eps * cur_u ** 2
            - lam[i, 0] * (params['a0'] - 2 * params['a1'] * x[0] - cur_u)
            + (lam[i, 1] - lam[i, 2]) * params['b3'] * x[1] * x[2]
        )
        dH_dy = (
            -lam[i, 1] * (
                params['b0'] - 2 * params['b1'] * x[1]
                - params['b3'] * x[0] * x[2]
                - params['b2'] * x[2] / (1 + params['e'] * x[1]) ** 2
            )
            - lam[i, 2] * (
                params['b3'] * x[0] * x[2]
                + params['b2'] * x[2] / (1 + params['e'] * x[1]) ** 2
            )
        )
        dH_dz = (
            -1.0
            + (lam[i, 1] - lam[i, 2]) * (
                params['b3'] * x[0] * x[1]
                + params['b2'] * x[1] / (1 + params['e'] * x[1])
            )
            + lam[i, 2] * params['c1']
        )

        lam[i - 1, :] = lam[i, :] - dt * np.array([dH_dA, dH_dy, dH_dz])

    return lam


def plot_comparison_results(years, patient_data, ptau_real):
    plt.rcParams['font.family']     = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    X_noctrl   = patient_data['X_noctrl']
    X_high     = patient_data['X_high']
    u_high     = patient_data['u_high']
    patient_id = patient_data['patient_id']

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3))
    try:
        fig.canvas.manager.set_window_title(f'患者 {patient_id} 的5年治疗方案对比')
    except AttributeError:
        pass

    ax = axes[0]
    ax.plot(years, X_noctrl[:, 0], 'r', linewidth=1.5)
    ax.plot(years, X_high[:, 0], 'b', linewidth=1.5)
    ax.set_ylabel('Aβ', fontsize=14)
    ax.set_xlabel('t (year)', fontsize=14)
    ax.legend(['No treatment', 'Treatment'],
              loc='best', fontsize=8, frameon=False)
    ax.tick_params(labelsize=12)
    for spine in ax.spines.values():
        spine.set_linewidth(1)

    ax = axes[1]
    ax.plot(years[-1], ptau_real, '*', markersize=6, color='r')
    ax.plot(years, X_high[:, 2], 'b', linewidth=1.5)
    ax.axvline(5, color='g', linestyle='--', linewidth=1.5)
    ax.set_ylabel('p-tau', fontsize=14)
    ax.set_xlabel('t (year)', fontsize=14)
    ax.legend(['Actual data', 'Treatment'],
              loc='best', fontsize=8, frameon=False)
    ax.tick_params(labelsize=12)
    for spine in ax.spines.values():
        spine.set_linewidth(1)

    ax = axes[2]
    ax.plot(years, u_high, 'b', linewidth=1.5)
    ax.set_ylabel('u', fontsize=14)
    ax.set_xlabel('t (year)', fontsize=14)
    ax.tick_params(labelsize=12)
    for spine in ax.spines.values():
        spine.set_linewidth(1)

    plt.tight_layout()
    plt.show()