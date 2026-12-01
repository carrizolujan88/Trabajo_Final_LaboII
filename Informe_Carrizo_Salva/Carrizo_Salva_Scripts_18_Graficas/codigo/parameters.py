"""Parametro fijo del experimento de barra de cobre Carrizo--Salva.

No se usa el ensayo anterior de 30 minutos. El valor beta se calibra con
EL ENSAYO 1 NUEVO DE 40 MIN y no se modifica con el ensayo 2.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Parameters:
    L: float = 0.504                 # m: longitud medida
    D: float = 0.008                 # m: diametro nominal
    masa_medida: float = 0.224       # kg: medida independiente
    rho: float = 8960.0             # kg/m3: cobre bibliografico
    cp: float = 385.0               # J/(kg K): cobre bibliografico
    k: float = 400.0                # W/(m K): cobre bibliografico
    n: int = 21                     # nodos; hay 20 intervalos
    dt: float = 2.0                 # s: paso temporal de Euler explicito
    t_inicio: float = 8.0           # s experimentales; INICIO PROVISIONAL
    metodo_inicial: str = "lineal"  # opcion primaria decidida en el proyecto
    beta_max: float = 0.003         # 1/s: limite de la busqueda numerica

    @property
    def alpha(self):
        return self.k / (self.rho * self.cp)

    @property
    def area(self):
        return np.pi * self.D**2 / 4

    @property
    def perimetro(self):
        return np.pi * self.D

    @property
    def masa_geom(self):
        return self.rho * self.area * self.L

    @property
    def dx(self):
        return self.L / (self.n - 1)

    @property
    def x(self):
        return np.linspace(0.0, self.L, self.n)

    @property
    def indices_lm35(self):
        if (self.n - 1) % 4:
            raise ValueError('n-1 debe ser multiplo de cuatro')
        return np.arange(0, self.n, (self.n - 1) // 4, dtype=int)

    @property
    def x_lm35(self):
        return self.x[self.indices_lm35]

    @property
    def posiciones_fuentes_aprox(self):
        # Solo descriptivas de la calefaccion previa, NO se activan en el solver.
        return [0.4095, 0.4725]  # m, revisar con el montaje si se midieron

    @property
    def posiciones_fuentes_ensayo2_aprox(self):
        """Dos fuentes a ±6.15 cm del sensor conectado a A3 (LM35 numero 4)."""
        x_A3 = float(self.x_lm35[3])
        return [x_A3-0.0615, x_A3+0.0615]

    def dt_max(self, beta):
        if beta < 0 or not np.isfinite(beta):
            raise ValueError('beta debe ser finito y no negativo')
        return 1 / (2 * self.alpha / self.dx**2 + beta)

    def comprobar(self, beta, dt=None):
        paso = self.dt if dt is None else float(dt)
        if min(self.L, self.D, self.rho, self.cp, self.k) <= 0 or self.n < 3:
            raise ValueError('Geometria o propiedades invalidas')
        if paso <= 0 or paso > self.dt_max(beta) * (1 + 1e-12):
            raise ValueError(f'Paso {paso} s fuera de condicion suficiente dt_max={self.dt_max(beta):.5g} s')
