"""Figuras listas para el informe: etiquetas y unidades SI."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from solver import media_espacial, media_espacial_desde_lm35, energia_relativa, perfil_inicial


def crear_figuras(d, p, beta, resultados, output):
    path = Path(output);path.mkdir(exist_ok=True, parents=True)
    t=d['t_abs']/60
    tm=d['t_modelo']/60
    M=d['lm'];Ta=d['amb'];P=resultados['pred'];U=resultados['U']
    t0=d['inicio_real']/60
    nombres=[f'LM35 {j}' for j in range(1,6)]
    colors=plt.rcParams['axes.prop_cycle'].by_key()['color']
    def save(n):
        plt.tight_layout();plt.savefig(path/n,dpi=180,bbox_inches='tight');plt.close()

    plt.figure(figsize=(10,5))
    for j in range(5):plt.plot(t,M[:,j],lw=1.0,color=colors[j],label=nombres[j])
    plt.plot(t,Ta,color='k',ls=':',label='DHT11 (ambiente)',lw=1.5)
    plt.axvline(t0,c='gray',ls='--',alpha=.8,label='Inicio modelo')
    plt.axvspan(0,t0,alpha=.12,color='orange')
    plt.xlabel('Tiempo desde inicio de adquisición (min)');plt.ylabel('Temperatura (°C)')
    plt.title('Ensayo 1 (40 min): mediciones originales');plt.grid(alpha=.25);plt.legend(ncol=3,fontsize=9)
    save('01_temperaturas_experimentales.png')

    fig,axes=plt.subplots(5,1,figsize=(10,11),sharex=True)
    for j,ax in enumerate(axes):
        ax.plot(tm,M[d['indice_inicio']:,j],lw=.9,color=colors[j],alpha=.75,label='Experimental')
        ax.plot(tm,P[:,j],lw=1.8,color='k',ls='--',label='Modelo')
        ax.set_ylabel(f'LM35 {j+1}\n(°C)');ax.grid(alpha=.25)
        if j==0: ax.legend(loc='best',ncol=2,fontsize=9)
    axes[-1].set_xlabel('Tiempo desde cierre adoptado (min)')
    fig.suptitle(rf'Modelo con Neumann: $\beta={beta:.4g}$ s$^{{-1}}$',fontsize=13)
    save('02_comparacion_cinco_sensores.png')

    x=p.x*100
    plt.figure(figsize=(9,4.8))
    plt.plot(x,resultados['T0_lineal'],lw=2,label='Lineal por tramos')
    plt.plot(x,resultados['T0_pchip'],ls='--',lw=1.5,label='PCHIP (sensibilidad)')
    plt.scatter(p.x_lm35*100,d['lm_modelo'][0],color='k',marker='o',s=42,zorder=5,label='Cinco LM35')
    plt.xlabel('Posición axial (cm)');plt.ylabel('Temperatura inicial (°C)')
    plt.title(f'Condición inicial reconstruida desde t_exp = {d["inicio_real"]:g} s')
    plt.grid(alpha=.25);plt.legend();save('03_perfil_inicial.png')

    plt.figure(figsize=(9,5))
    for minute in (0,2,5,10,20,30,39.8):
        j=np.argmin(abs(tm-minute));plt.plot(x,U[j],lw=1.5,label=f'{tm[j]:.1f} min')
    plt.xlabel('Posición axial (cm)');plt.ylabel('Temperatura (°C)')
    plt.title('Perfiles axiales simulados (21 nodos)');plt.grid(alpha=.25);plt.legend(ncol=4,fontsize=9)
    save('04_perfiles_axiales.png')

    mu_exp=media_espacial_desde_lm35(d['lm_modelo'])
    mu_model=media_espacial(U,p)
    plt.figure(figsize=(9,5))
    plt.plot(tm,mu_exp,label='Experimental: integración lineal de 5 puntos',lw=1.4)
    plt.plot(tm,mu_model,label='Modelo: promedio espacial (21 nodos)',lw=1.8)
    plt.plot(tm,np.mean(d['lm_modelo'],axis=1),label='Promedio aritmético de 5 LM35',ls=':',alpha=.9)
    plt.xlabel('Tiempo desde cierre adoptado (min)');plt.ylabel('Temperatura media (°C)')
    plt.title('Enfriamiento global: distintas estimaciones de temperatura media');plt.grid(alpha=.25);plt.legend(fontsize=8)
    save('05_temperatura_media.png')

    plt.figure(figsize=(9,5))
    plt.plot(tm,np.ptp(d['lm_modelo'],axis=1),label='Medido: max-min entre LM35',lw=1.2)
    plt.plot(tm,np.ptp(P,axis=1),label='Modelo: max-min en los mismos 5 nodos',lw=1.8)
    plt.xlabel('Tiempo desde cierre adoptado (min)');plt.ylabel('Diferencia máxima entre sensores (°C)')
    plt.title('Desaparición del contraste térmico axial');plt.grid(alpha=.25);plt.legend()
    save('06_diferencias_entre_sensores.png')

    fig,axes=plt.subplots(5,1,figsize=(10,10),sharex=True)
    for j,ax in enumerate(axes):
        ax.plot(tm,P[:,j]-d['lm_modelo'][:,j],lw=1,color=colors[j])
        ax.axhline(0,c='k',lw=.7,ls=':')
        ax.set_ylabel(f'LM35 {j+1}\n(°C)');ax.grid(alpha=.25)
    axes[-1].set_xlabel('Tiempo desde cierre adoptado (min)')
    fig.suptitle('Residuo = temperatura simulada - temperatura medida',fontsize=13)
    save('07_residuos.png')

    E=energia_relativa(U,p);E0=energia_relativa(resultados['U_aislado'],p)
    plt.figure(figsize=(9,5));plt.plot(tm,E,label=r'Con pérdidas: $\beta>0$',lw=1.8)
    plt.plot(tm,E0,label=r'Aislado: $\beta=0$',ls='--',lw=1.8)
    plt.xlabel('Tiempo desde cierre adoptado (min)');plt.ylabel('Variación de energía sensible relativa (J)')
    plt.title('Balance de energía de la simulación');plt.grid(alpha=.25);plt.legend()
    save('08_balance_energia.png')

    fig,ax=plt.subplots(figsize=(9,4.5));xval=[r['inicio_s'] for r in resultados['sens_inicio']];yval=[r['beta']*1e4 for r in resultados['sens_inicio']]
    ax.plot(xval,yval,marker='o',lw=1.6)
    ax.axvline(d['inicio_real'],c='k',ls=':',alpha=.8,label='Inicio adoptado')
    ax.set_xlabel('Instante de inicio del modelo en el TXT (s)')
    ax.set_ylabel(r'Coeficiente ajustado $\beta$ ($10^{-4}$ s$^{-1}$)')
    ax.set_title('Sensibilidad del ajuste al instante inicial');ax.grid(alpha=.25);ax.legend()
    save('09_sensibilidad_inicio.png')

    return [str(p) for p in sorted(path.glob('*.png'))]


def crear_figuras_prediccion(d, p, beta_fijo, U, P, salida, P_pchip=None, T0_ensayo1=None):
    """Figuras para evaluacion predictiva del segundo ensayo; nunca ajusta beta."""
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    tm = d['t_modelo'] / 60
    te = d['t_abs'] / 60
    med = d['lm_modelo']
    tot = d['lm']
    color = plt.rcParams['axes.prop_cycle'].by_key()['color']
    nombres = [f'LM35 A{i}' for i in range(5)]
    files=[]

    def save(name):
        plt.tight_layout()
        path=salida/name
        plt.savefig(path, dpi=170, bbox_inches='tight')
        plt.close()
        files.append(str(path))

    plt.figure(figsize=(10,5))
    for j in range(5):
        plt.plot(te,tot[:,j],linewidth=1,color=color[j],label=nombres[j])
    plt.plot(te,d['amb'],ls=':',c='k',lw=1.3,label='Ambiente (DHT11)')
    plt.axvline(d['inicio_real']/60,ls='--',c='gray',label='Inicio numérico adoptado')
    plt.axvspan(0,d['inicio_real']/60,color='orange',alpha=.14)
    plt.xlabel('Tiempo de adquisición (min)')
    plt.ylabel('Temperatura (°C)')
    plt.title('Ensayo 2: mediciones experimentales (perfil distinto)')
    plt.grid(alpha=.25);plt.legend(ncol=3,fontsize=9)
    save('01_temperaturas_experimentales.png')

    fig,axes=plt.subplots(5,1,figsize=(10,11),sharex=True)
    for j,ax in enumerate(axes):
        ax.plot(tm,med[:,j],lw=1,color=color[j],label='Medido')
        ax.plot(tm,P[:,j],ls='--',color='black',lw=1.6,label='Predicho')
        ax.set_ylabel(f'{nombres[j]}\n(°C)');ax.grid(alpha=.2)
        if j==0:ax.legend(ncol=2,loc='upper right',fontsize=9)
    axes[-1].set_xlabel('Tiempo desde inicio numérico adoptado (min)')
    fig.suptitle(rf'Predicción con $\beta_1={beta_fijo:.5g}$ s$^{{-1}}$ fijo (sin ajuste)',fontsize=12)
    save('02_comparacion_cinco_sensores.png')

    x=p.x*100
    l=perfil_inicial(d['lm_modelo'][0],p,'lineal')
    pc=perfil_inicial(d['lm_modelo'][0],p,'pchip')
    source=np.array(p.posiciones_fuentes_ensayo2_aprox)*100
    plt.figure(figsize=(9,5))
    plt.plot(x,l,lw=2,label='Interpolación lineal (principal)')
    plt.plot(x,pc,ls='--',lw=1.3,label='PCHIP (sensibilidad)')
    plt.scatter(p.x_lm35*100,d['lm_modelo'][0],c='k',s=36,zorder=5,label='LM35')
    for k,source_x in enumerate(source):
        plt.axvline(source_x,c='orange',lw=1.5,ls=':',label='Posición aprox. de las fuentes' if k==0 else None)
    plt.xlabel('Posición axial (cm)');plt.ylabel('Temperatura (°C)')
    plt.title(f'Ensayo 2: perfil inicial desde t = {d["inicio_real"]:.3f} s')
    plt.grid(alpha=.2);plt.legend(fontsize=9)
    save('03_perfil_inicial_y_fuentes.png')

    plt.figure(figsize=(9,5))
    for minute in [0,2,5,10,20,30,39.5]:
        j=int(np.argmin(abs(tm-minute)))
        plt.plot(x,U[j],lw=1.45,label=f'{tm[j]:.1f} min')
    plt.xlabel('Posición axial (cm)');plt.ylabel('Temperatura (°C)')
    plt.title('Perfiles 1D predichos (21 nodos, sin reajuste)')
    plt.legend(ncol=4,fontsize=8);plt.grid(alpha=.2)
    save('04_perfiles_predichos.png')

    plt.figure(figsize=(9,5))
    plt.plot(tm,media_espacial_desde_lm35(med),lw=1.3,label='Experimental: integración trapezoidal (5 LM35)')
    plt.plot(tm,media_espacial(U,p),lw=1.8,label='Modelo: media espacial (21 nodos)')
    plt.plot(tm,med.mean(axis=1),lw=1,ls=':',label='Media aritmética de 5 LM35')
    plt.xlabel('Tiempo desde inicio numérico (min)');plt.ylabel('Temperatura (°C)')
    plt.title('Ensayo 2: enfriamiento medio, beta fijo')
    plt.grid(alpha=.25);plt.legend(fontsize=9)
    save('05_temperatura_media.png')

    plt.figure(figsize=(9,5))
    plt.plot(tm,np.ptp(med,axis=1),lw=1.3,label='Experimental: máximo - mínimo LM35')
    plt.plot(tm,np.ptp(P,axis=1),lw=1.8,label='Modelo: máximo - mínimo en 5 posiciones')
    plt.xlabel('Tiempo desde inicio numérico (min)');plt.ylabel('Diferencia entre LM35 (°C)')
    plt.title('Ensayo 2: la redistribución axial se predice demasiado rápida')
    plt.grid(alpha=.25);plt.legend(fontsize=9)
    save('06_diferencias_entre_sensores.png')

    err = P-med
    fig, axes=plt.subplots(5,1,figsize=(10,10),sharex=True)
    for j,ax in enumerate(axes):
        ax.plot(tm,err[:,j],lw=1.0,color=color[j])
        ax.axhline(0,c='k',lw=.7,ls=':')
        ax.set_ylabel(f'{nombres[j]}\n(°C)');ax.grid(alpha=.25)
    axes[-1].set_xlabel('Tiempo desde inicio numérico adoptado (min)')
    fig.suptitle('Residuos predictivos (predicho - medido), beta sin reajuste',fontsize=12)
    save('07_residuos_prediccion.png')

    if P_pchip is not None:
        plt.figure(figsize=(9,5))
        plt.plot(tm,np.sqrt(np.mean((P-med)**2,axis=1)),label='Error instantáneo RMS: lineal',lw=1.2)
        plt.plot(tm,np.sqrt(np.mean((P_pchip-med)**2,axis=1)),label='Error instantáneo RMS: PCHIP',lw=1.2,ls='--')
        plt.xlabel('Tiempo desde inicio numérico (min)')
        plt.ylabel('RMS instantáneo de los cinco LM35 (°C)')
        plt.title('Sensibilidad de la predicción a la interpolación inicial: beta fijo')
        plt.grid(alpha=.25);plt.legend()
        save('08_sensibilidad_interpolacion.png')

    if T0_ensayo1 is not None:
        plt.figure(figsize=(9,5))
        plt.plot(x,T0_ensayo1,lw=1.9,marker='o',label='Ensayo 1: extremo derecho más caliente')
        plt.plot(x,l,lw=1.9,marker='s',markevery=5,label='Ensayo 2: máximo cerca de A3')
        plt.scatter(p.x_lm35*100,d['lm_modelo'][0],marker='s',c='k',s=24,zorder=5,label='LM35 ensayo 2')
        plt.xlabel('Posición axial (cm)')
        plt.ylabel('Temperatura inicial (°C)')
        plt.title('Comparación de perfiles iniciales: ensayos 1 y 2')
        plt.grid(alpha=.25)
        plt.legend(fontsize=9)
        save('09_comparacion_perfiles_iniciales.png')

    return files
