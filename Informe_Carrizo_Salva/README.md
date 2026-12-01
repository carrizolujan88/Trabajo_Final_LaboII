# Carrizo–Salva — Ensayos 1 y 2 (40 minutos)

Proyecto reproducible en Python para la conducción axial en barra de cobre con pérdidas distribuidas. **El valor de beta se calibra solo en el ensayo 1** y se conserva fijo al predecir el ensayo 2. Ningún dato del ensayo 2 modifica el coeficiente.

## Archivos

- `parameters.py`: geometría, constantes del cobre, 21 nodos, posiciones de LM35 y fuentes de calentamiento (solo descriptivas).
- `solver.py`: balance conservativo con volúmenes de control, Neumann 0, Euler explícito; media espacial y verificación modal.
- `graphics.py`: gráficas de calibración del ensayo 1 y predicción del ensayo 2.
- `main.py`: lectura de TXT, ajuste del coeficiente con el ensayo 1, aplicación fija en ensayo 2 y salida de tablas.
- `datos/ensayo1_40min.txt`: ensayo 1 de 1201 mediciones, calibración.
- `datos/ensayo1_2.txt`: nombre original del archivo aportado para **ensayo 2**, 1200 mediciones.
- `resultados/ensayo2_prediccion`: figuras, tablas y resultados del ensayo 2 con beta fijo.

## Instalación

```bash
python -m pip install -r requirements.txt
```

## Ejecución reproducible

Desde esta carpeta:

```bash
python main.py --archivo datos/ensayo1_40min.txt --inicio 8 --ensayo2 datos/ensayo1_2.txt --inicio2 8 --salida resultados
```

- `--inicio 8`: primera muestra usada del **ensayo 1**; su cierre fue aproximadamente después de 5 s, por lo que 8 s es una elección documentada.
- `--inicio2 8`: umbral adoptado para el **ensayo 2**. En su TXT la primera muestra igual o posterior es `8.001 s`. En ambos ensayos las fuentes se retiraron aproximadamente a los 5 segundos, y se adopta este inicio posterior al cierre.
- Se utilizan los tiempos reales de los TXT, cuyo muestreo es aproximadamente 2 s (incluye pequeñas variaciones de 0.001 s).
- Para comprobar la sensibilidad al instante de cierre del ensayo 2, cambiar **solo** `--inicio2` y comparar las métricas; no reajustar `beta` con datos del ensayo 2.
- `--fit-minutos` por defecto no limita el ensayo 1: calibra beta usando todos los tiempos posteriores al cierre adoptado.

## Parámetros principales

- Barra cilíndrica maciza: L = 0.504 m, D = 0.008 m, con 5 LM35 distribuidos axialmente.
- 21 nodos equiespaciados; dx = 0.0252 m, dt nominal = 2 s.
- Fuente izquierda ensayo 2: aprox. 31.65 cm desde A0, fuente derecha aprox. 43.95 cm, al estar ambas a 6.15 cm del LM35 conectado a A3 (x = 37.80 cm).
- Condiciones en extremos: solo **Neumann homogéneas**; término de pérdidas térmicas distribuidas beta>=0.
- Temperatura ambiente: DHT11 exterior; se presume igual al ambiente de la caja **por indicación docente**.
- Difusividad del cobre fijada con k=400 W/(m K), rho=8960 kg/m^3, cp=385 J/(kg K).
- Perfil inicial principal: interpolación lineal por tramos; PCHIP se usa únicamente para analizar sensibilidad.

## Resultados de referencia

- Calibración ensayo 1: beta = 0.00062173501759 1/s; RMSE = 1.9251 °C.
- Predicción del ensayo 2 SIN reajuste: RMSE = 2.2568 °C.
- Media espacial estimada (trapecios de 5 LM35), ensayo 2: 48.385 °C inicial, 28.960 °C final.
- Media predicha (21 nodos), ensayo 2: 48.385 °C inicial, 28.966887 °C final.
- Diferencia máxima entre los cinco LM35 medida a los 10 min de simulación: 7.82 °C; predicha: 1.44 °C.

## Alcance y limitaciones

El segundo ensayo **no está calibrado**: prueba la capacidad predictiva del coeficiente del primero, no la validez universal del modelo. La buena coincidencia final de la media espacial no implica predicción precisa de las diferencias entre sensores. El retardo y sesgos de calibración de los LM35 no fueron determinados independientemente con los datos de esta entrega. El instante de retirada fue confirmado como aproximadamente 5 segundos en ambos ensayos; el inicio a 8 segundos es una elección numérica posterior al cierre, no una medición exacta del cierre.

## Graficas generadas

Al ejecutar el comando desde esta carpeta se generan **9 graficas del ensayo 1** (`resultados/01_...` a `09_...`) y **9 graficas del ensayo 2** (`resultados/ensayo2_prediccion/01_...` a `09_...`).

Todas las funciones de dibujo están en `graphics.py`. La funcion `crear_figuras` genera el ensayo 1 y `crear_figuras_prediccion` el ensayo 2. `main.py` lee los datos, ajusta beta con ensayo 1 y llama a ambas funciones. `solver.py` y `parameters.py` son indispensables para calcular los datos de las figuras; no se utiliza el script serial.
