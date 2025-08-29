import jax
import jax.numpy as jnp
import numpy as np

# Вычисление символов Кристоффеля с использованием JAX
def christoffel(params, fun):
    # Градиент и гессиан

    grad_f = jax.grad(f)
    hessian_f = jax.hessian(f)

    grad = grad_f(params)
    hess = hessian_f(params)
    
    # Первые производные
    fx, fy = grad
    # Вторые производные
    fxx, fxy = hess[0, 0], hess[0, 1]
    fyy = hess[1, 1]
    
    # Коэффициенты метрики
    E = 1 + fx**2
    F_val = fx * fy
    G = 1 + fy**2
    det = E * G - F_val**2
    
    # Производные метрики
    E_x = 2 * fx * fxx
    E_y = 2 * fx * fxy
    F_x = fxx * fy + fx * fxy
    F_y = fxy * fy + fx * fyy
    G_x = 2 * fy * fxy
    G_y = 2 * fy * fyy
    
    # Обратная метрика
    g11 = G / det
    g12 = -F_val / det
    g22 = E / det
    
    # Символы Кристоффеля
    Gamma1_11 = 0.5 * (g11 * E_x + g12 * (2 * F_x - E_y))
    Gamma1_12 = 0.5 * (g11 * E_y + g12 * (2 * F_y - G_x))
    Gamma1_22 = 0.5 * (g11 * (2 * F_y - G_x) + g12 * G_y)
    
    Gamma2_11 = 0.5 * (g12 * E_x + g22 * (2 * F_x - E_y))
    Gamma2_12 = 0.5 * (g12 * E_y + g22 * G_x)
    Gamma2_22 = 0.5 * (g12 * (2 * F_y - G_x) + g22 * G_y)
    
    return jnp.array([Gamma1_11, Gamma1_12, Gamma1_22, 
                      Gamma2_11, Gamma2_12, Gamma2_22])

# Система ОДУ для геодезических (векторная версия)
def geodesic_derivatives(t, state, fun):
    params = state[:2]
    velocities = state[2:]
    
    # Получаем символы Кристоффеля
    G = christoffel(params, fun)  # TODO dont recreate grad all every time
    
    # Распаковываем символы
    G1_11, G1_12, G1_22, G2_11, G2_12, G2_22 = G
    
    # Вычисляем ускорения
    u, v = velocities
    du_dt = -(G1_11 * u**2 + 2 * G1_12 * u * v + G1_22 * v**2)
    dv_dt = -(G2_11 * u**2 + 2 * G2_12 * u * v + G2_22 * v**2)
    
    # Возвращаем производные состояния
    return jnp.array([u, v, du_dt, dv_dt])

# Векторизованный метод Рунге-Кутты 4-го порядка
def rk4_step(state, t, dt, deriv_func):
    k1 = deriv_func(t, state)
    k2 = deriv_func(t + dt/2, state + dt/2 * k1)
    k3 = deriv_func(t + dt/2, state + dt/2 * k2)
    k4 = deriv_func(t + dt, state + dt * k3)
    
    return state + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
