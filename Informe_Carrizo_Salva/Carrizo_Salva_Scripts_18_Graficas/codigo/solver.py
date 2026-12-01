"""FV y diferencias finitas explicitas de calor 1D, SOLO extremos Neumann 0.

Para i interior: dTi/dt = alpha*(Ti-1 - 2Ti + Ti+1)/dx²-beta*(Ti-Ta)
Para extremos: factor 2 por vol. de control de longitud dx/2.
La matriz discreta conserva energia exactamente cuando beta=0, con pesos
(1/2,1,...,1,1/2). No existe condicion Robin.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator


def perfil_inicial(medicion_5, p, metodo='lineal'):
    v = np.asarray(medicion_5, dtype=float)
    if v.shape != (5,) or not np.all(np.isfinite(v)):
        raise ValueError('Se requieren cinco lecturas finitas')
    if metodo == 'lineal':
        return np.interp(p.x, p.x_lm35, v)
    if metodo == 'pchip':
        return np.asarray(PchipInterpolator(p.x_lm35, v)(p.x), dtype=float)
    raise ValueError('metodo inicial debe ser lineal o pchip')


def rhs(T, ta, beta, p):
    """Balance energia / capacidad termica de cada volumen de control."""
    d = np.empty_like(T)
    coef = p.alpha / p.dx**2
    d[1:-1] = coef * (T[:-2] - 2 * T[1:-1] + T[2:])
    d[0] = 2 * coef * (T[1] - T[0])
    d[-1] = 2 * coef * (T[-2] - T[-1])
    return d - beta * (T - ta)


def simular(T0, t_obs, amb_obs, p, beta, dt=None):
    """Euler explicito, entrega un perfil por cada tiempo experimental observado.

    Si se refina dt, subdivide cada intervalo observado en pasos de <=dt y
    aproxima Ta(t) linealmente dentro de cada intervalo (datos DHT11).
    """
    t = np.asarray(t_obs, dtype=float)
    ta = np.asarray(amb_obs, dtype=float)
    Y0 = np.asarray(T0, dtype=float)
    step = p.dt if dt is None else float(dt)
    p.comprobar(beta, step)
    if len(t) < 2 or t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError('Tiempo debe empezar en 0 y ser estrictamente creciente')
    if len(ta) != len(t) or not np.all(np.isfinite(ta)):
        raise ValueError('Ambiente debe contener una medicion finita por instante')
    if Y0.shape != (p.n,) or not np.all(np.isfinite(Y0)):
        raise ValueError(f'Estado inicial: se necesitan {p.n} nodos finitos')
    sol = np.empty((len(t), p.n))
    sol[0] = Y0
    for j in range(len(t) - 1):
        nsub = int(np.ceil((t[j+1] - t[j]) / step - 1e-12))
        nsub = max(nsub, 1)
        h = (t[j+1] - t[j]) / nsub
        U = sol[j].copy()
        for m in range(nsub):
            frac = m/nsub
            Ta_local = ta[j] + frac*(ta[j+1] - ta[j])
            U += h * rhs(U, Ta_local, beta, p)
        sol[j+1] = U
    return sol


def media_espacial(T, p):
    w = np.ones(p.n)
    w[0] = w[-1] = 0.5
    return np.asarray(T) @ w / (p.n - 1)


def media_espacial_desde_lm35(lm):
    """Estimacion por trapecios a partir de los CINCO valores, no media aritmetica."""
    v = np.asarray(lm)
    return (0.5*v[...,0] + v[...,1] + v[...,2] + v[...,3] + 0.5*v[...,4]) / 4


def energia_relativa(T, p):
    """J, relativa al primer instante; masa estimada por geometria y rho."""
    mean = media_espacial(T, p)
    return p.masa_geom*p.cp*(mean - mean[0])


def solucion_modo_continuo(t, p, media=30.0, ampl=12.0):
    return media + ampl*np.cos(np.pi*p.x/p.L)*np.exp(-p.alpha*(np.pi/p.L)**2*t)


def solucion_modo_semidiscreto(t, p, media=30.0, ampl=12.0):
    lam = 4*p.alpha/p.dx**2 * np.sin(np.pi/(2*(p.n-1)))**2
    return media + ampl*np.cos(np.pi*p.x/p.L)*np.exp(-lam*t)


def verificar():
    """Modo Neumann, conservacion exacta cuando beta=0 y dos refinamientos."""
    from dataclasses import replace
    p = __import__('parameters').Parameters()
    final = 240.0
    cases = []
    for n in (11, 21, 41):
        q = replace(p, n=n)
        t = np.arange(0, final+0.025, 0.05)
        T0 = 30 + 12*np.cos(np.pi*q.x/q.L)
        U = simular(T0, t, np.full(len(t),23.0), q, 0., dt=0.05)
        err = np.max(np.abs(U[-1] - solucion_modo_continuo(final,q)))
        cases.append({'tipo':'espacial','n':n,'dt_s':0.05,'error_C':float(err)})
    for dt in (2.0, 1.0, 0.5, 0.25):
        t=np.arange(0,final+1,2.)
        T0=30+12*np.cos(np.pi*p.x/p.L)
        U=simular(T0,t,np.full(len(t),23.0),p,0.,dt=dt)
        err=np.max(np.abs(U[-1]-solucion_modo_semidiscreto(final,p)))
        cases.append({'tipo':'temporal','n':p.n,'dt_s':dt,'error_C':float(err)})
    t = np.arange(0, 2400+2,2.)
    X0 = 20 + 30 * np.exp(-((p.x-0.43)/0.09)**2)
    isolated = simular(X0,t,np.full(len(t),23.),p,0.)
    E = energia_relativa(isolated,p)
    return cases, float(np.max(abs(E))), float(np.max(abs(E))/(p.masa_geom*p.cp*max(abs(media_espacial(X0,p)),1)))
