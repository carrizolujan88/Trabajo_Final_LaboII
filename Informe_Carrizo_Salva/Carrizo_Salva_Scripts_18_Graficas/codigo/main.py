"""Carrizo-Salva: analisis oficial del ensayo 1 NUEVO de 40 minutos.

Instalar: python -m pip install numpy scipy matplotlib
Ejecutar: python main.py
Sensibilidad al cierre: python main.py --inicio 10
Cambiar archivo: python main.py --archivo datos/ensayo1_40min.txt

Por defecto, beta se ajusta usando TODO el ensayo 1 (desde el cierre elegido).
La prueba de las primeras 20 min es una comprobacion aparte, NO el beta final.
Para el ensayo 2 se conserva beta del ensayo 1 sin volver a optimizar.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from parameters import Parameters
from solver import (perfil_inicial, simular, media_espacial,
                    media_espacial_desde_lm35, verificar)
from graphics import crear_figuras, crear_figuras_prediccion

HERE = Path(__file__).resolve().parent
SENSOR_COLUMNS = [f'lm35_{i}_C' for i in range(1,6)]


def cargar_txt(path):
    p=Path(path)
    arr=np.genfromtxt(p,delimiter='\t',names=True,encoding='utf-8-sig',dtype=float)
    headers=set(arr.dtype.names or ())
    required={'tiempo_s','ambiente_C','humedad_pct',*SENSOR_COLUMNS}
    if not required.issubset(headers):
        raise ValueError('Faltan columnas en TXT: '+str(required-headers))
    time=np.atleast_1d(arr['tiempo_s'])
    lm=np.column_stack([arr[n] for n in SENSOR_COLUMNS])
    env=np.atleast_1d(arr['ambiente_C'])
    humidity=np.atleast_1d(arr['humedad_pct'])
    if len(time)<10 or not np.all(np.isfinite(time)) or np.any(np.diff(time)<=0):
        raise ValueError('Tiempos invalidos o archivo demasiado corto')
    if not np.all(np.isfinite(lm)):
        raise ValueError('Hay valores faltantes entre los cinco LM35; revisar archivo')
    valid=np.isfinite(env)
    if not np.any(valid):
        raise ValueError('No hay temperaturas ambientales validas')
    env=np.interp(time,time[valid],env[valid])
    return {'t_abs':time,'lm':lm,'amb':env,'humedad':humidity,
            'n_amb_faltantes':int(np.sum(~valid)),
            'ruta':str(p.resolve())}


def preparar(reg,inicio):
    idx=int(np.searchsorted(reg['t_abs'],inicio,'left'))
    if idx<0 or idx>=len(reg['t_abs'])-10:
        raise ValueError('Instante inicial fuera del rango')
    ts=reg['t_abs'][idx:]
    d={**reg,'inicio_real':float(ts[0]),'indice_inicio':idx,
       't_modelo':ts-ts[0], 'lm_modelo':reg['lm'][idx:],
       'amb_modelo':reg['amb'][idx:]}
    return d


def sim_y_pred(d,p,beta,interp='lineal',dt=None):
    T0=perfil_inicial(d['lm_modelo'][0],p,interp)
    U=simular(T0,d['t_modelo'],d['amb_modelo'],p,beta,dt=dt)
    return U,U[:,p.indices_lm35]


def ajustar_beta(d,p,metodo='lineal',minutos=None):
    """MSE de los 5 LM35, beta>=0; alpha fijo bibliografico."""
    if minutos is None: mask=np.ones(len(d['t_modelo']),dtype=bool)
    else:mask=d['t_modelo']<=minutos*60+1e-10
    if mask.sum()<10:
        raise ValueError('Se requieren 10 o mas muestras para el ajuste')
    t=d['t_modelo'][mask]
    a=d['amb_modelo'][mask]
    data=d['lm_modelo'][mask]
    T0=perfil_inicial(d['lm_modelo'][0],p,metodo)
    def mse(beta):
        U=simular(T0,t,a,p,float(beta))
        return float(np.mean((U[:,p.indices_lm35]-data)**2))
    r=minimize_scalar(mse,bounds=(0,p.beta_max),method='bounded',
                      options={'xatol':1e-12})
    b=float(r.x) if r.fun < mse(0.0) else 0.0
    return b, float(np.sqrt(mse(b)))


def guardar_tsv(path,head,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,delimiter='\t')
        writer.writerow(head)
        writer.writerows(rows)


def calculos_ensayo1(reg,p,t_inicio,fitmin,salida):
    d=preparar(reg,t_inicio)
    b,rmse_fit=ajustar_beta(d,p,metodo='lineal',minutos=fitmin)
    p.comprobar(b)
    U,P=sim_y_pred(d,p,b,'lineal')
    U0,_=sim_y_pred(d,p,0,'lineal')
    T0_lineal=perfil_inicial(d['lm_modelo'][0],p,'lineal')
    T0_pchip=perfil_inicial(d['lm_modelo'][0],p,'pchip')
    U_alt,P_alt=sim_y_pred(d,p,b,'pchip')
    err=P-d['lm_modelo']
    M=d['lm_modelo']
    temporal=[]
    for c in [10,20,30,40]:
        bc,rmse_c=ajustar_beta(d,p,metodo='lineal',minutos=c)
        temporal.append({'minutos_ajuste':c,'beta':bc,'rmse_dentro_C':rmse_c})
    inicio=[]
    for si in [6,8,10,12]:
        di=preparar(reg,si)
        bi,ei=ajustar_beta(di,p,'lineal',minutos=fitmin)
        inicio.append({'inicio_s':float(si),'beta':bi,'rmse_C':ei})
    verf,errorE,errorErel=verificar()
    delta_model=np.ptp(P,axis=1)
    delta_exp=np.ptp(M,axis=1)
    mean_exp=media_espacial_desde_lm35(M)
    mean_model=media_espacial(U,p)
    mu_T0=media_espacial(T0_lineal,p)
    sen_rmse=np.sqrt(np.mean(err**2,axis=0))
    sen_bias=np.mean(err,axis=0)
    sen_max=[]
    for j in range(5):
        im=int(np.argmax(reg['lm'][:,j]))
        sen_max.append({'sensor':j+1,'maximo_C':float(reg['lm'][im,j]),
                        'tiempo_max_s':float(reg['t_abs'][im])})
    all_rmse=float(np.sqrt(np.mean(err**2)))
    sens_interp=float(np.sqrt(np.mean((P_alt-M)**2)))
    rmse_beta0=float(np.sqrt(np.mean((U0[:,p.indices_lm35]-M)**2)))
    info={
      'nombre':'ensayo1_nuevo_40min','origen_modelo_experimental_s':d['inicio_real'],
      'origen_provisional':True,'momento_retiro_fuentes_s_aprox':5,
      'n_registros_originales':len(reg['t_abs']),
      'duracion_original_s':float(reg['t_abs'][-1]-reg['t_abs'][0]),
      'duracion_simulacion_s':float(d['t_modelo'][-1]),
      'n_datos_fit':int(np.sum(d['t_modelo']<=((fitmin*60+1e-10) if fitmin is not None else np.inf))),
      'ventana_ajuste_min':fitmin if fitmin is not None else 'total desde cierre',
      'temperatura_ambiente_min_C':float(np.min(reg['amb'])),
      'temperatura_ambiente_max_C':float(np.max(reg['amb'])),
      'beta_s_inverse':b, 'alpha_m2_s':p.alpha,
      'h_ef_equivalente_W_m2_K':b*p.rho*p.cp*p.area/p.perimetro,
      'tau_perdidas_s':1/b if b>0 else None,
      'tau_difusion_primer_modo_s':p.L**2/(np.pi**2*p.alpha),
      'paso_limite_estabilidad_s':p.dt_max(b),
      'factor_2r_mas_s':2*p.alpha*p.dt/p.dx**2+b*p.dt,
      'rmse_global_C':all_rmse,
      'rmse_beta0_C':rmse_beta0,
      'rmse_por_sensor_C':sen_rmse.tolist(),
      'sesgo_por_sensor_C':sen_bias.tolist(),
      'rmse_pchip_con_beta_lineal_C':sens_interp,
      'beta_ajustado_pchip_s_inverse':ajustar_beta(d,p,'pchip',minutos=fitmin)[0],
      'media_inicial_espacial_C':float(mu_T0),
      'media_final_exp_estimada_C':float(mean_exp[-1]),
      'media_final_modelo_C':float(mean_model[-1]),
      'diferencia_max_inicial_C':float(delta_exp[0]),
      'diferencia_max_final_C':float(delta_exp[-1]),
      'energy_change_sim_J':float(p.masa_geom*p.cp*(mean_model[-1]-mean_model[0])),
      'max_error_conservacion_beta0_J':errorE,
      'max_error_rel_conservacion_beta0':errorErel,
      'sens_inicio':inicio,'sens_ventana':temporal,'picos_lm35':sen_max,
      'refinamientos':verf,
      'hipotesis_ambiente':'DHT11 fuera del sarcofago; se supone ambiente interior igual al exterior por indicacion del docente',
      'hipotesis_interpolacion':'lineal por tramos es primaria; PCHIP se analiza solo como sensibilidad',
      'hipotesis_retraso':'retardo no modelado; pendiente caracterizacion independiente',
      'modelo_extremos':'Neumann homogenea; sin Robin',
    }
    salida=Path(salida);salida.mkdir(parents=True,exist_ok=True)
    guardar_tsv(salida/'01_medidas_originales_con_media_estimada.tsv',
                ['t_experimental_s',*SENSOR_COLUMNS,'ambiente_DHT11_C','humedad_pct',
                 'media_lm35_C','media_espacial_lineal_estimada_C','contraste_max_min_C'],
                zip(reg['t_abs'],*reg['lm'].T,reg['amb'],reg['humedad'],
                    np.mean(reg['lm'],axis=1),media_espacial_desde_lm35(reg['lm']),
                    np.ptp(reg['lm'],axis=1)))
    guardar_tsv(salida/'02_comparacion_cinco_lm35.tsv',
                ['t_experimental_s','t_simulacion_s']+
                [z for j in range(5) for z in (f'LM35_{j+1}_medido_C',f'LM35_{j+1}_modelo_C',f'LM35_{j+1}_residuo_C')],
                zip(d['t_modelo']+d['inicio_real'],d['t_modelo'],
                    *[val for j in range(5) for val in (M[:,j],P[:,j],err[:,j])]))
    guardar_tsv(salida/'03_perfiles_21_nodos.tsv',
                ['t_modelo_s']+[f'T_nodo_{i:02d}_C' for i in range(p.n)],
                zip(d['t_modelo'],*U.T))
    guardar_tsv(salida/'04_medias_y_contrastes.tsv',
                ['t_modelo_s','media_exp_trapecio_C','media_modelo_C','promedio_5_LM35_C',
                 'contraste_exp_max_min_C','contraste_modelo_max_min_C'],
                zip(d['t_modelo'],mean_exp,mean_model,M.mean(axis=1),delta_exp,delta_model))
    guardar_tsv(salida/'05_sensibilidad_inicial.tsv',
                ['t_inicio_experimental_s','beta_1_s','RMSE_ajuste_C'],
                ([q['inicio_s'],q['beta'],q['rmse_C']] for q in inicio))
    guardar_tsv(salida/'06_sensibilidad_ventana.tsv',
                ['duracion_ajuste_min','beta_1_s','RMSE_ajuste_C'],
                ([q['minutos_ajuste'],q['beta'],q['rmse_dentro_C']] for q in temporal))
    guardar_tsv(salida/'07_verificacion_refinamiento.tsv',
                ['tipo','n_nodos','paso_s','error_modal_C'],
                ([q['tipo'],q['n'],q['dt_s'],q['error_C']] for q in verf))
    with (salida/'resultados.json').open('w',encoding='utf-8') as f:json.dump(info,f,ensure_ascii=False,indent=2)
    res={'U':U,'U_aislado':U0,'pred':P,'T0_lineal':T0_lineal,'T0_pchip':T0_pchip,
         'sens_inicio':inicio}
    files=crear_figuras(d,p,b,res,salida)
    with (salida/'resumen.txt').open('w',encoding='utf-8') as f:
        f.write('ANALISIS PRELIMINAR: NUEVO ENSAYO1 DE 40 MINUTOS\n')
        f.write('Solo se uso ensayo1_40min.txt, NO datos previos.\n')
        f.write(f'Inicio provisional modelo: t_exp={d["inicio_real"]:g} s; fuentes retiradas aproximadamente en t=5 s.\n')
        f.write(f'Beta calibrado: {b:.9g} 1/s (intervalo ajuste: {info["ventana_ajuste_min"]}).\n')
        f.write(f'RMSE global: {all_rmse:.4f} °C; RMSE ideal beta=0: {rmse_beta0:.3f} °C.\n')
        f.write(f'RMSE por LM35: {sen_rmse}\n')
        f.write(f'Beta PCHIP (refit informativo): {info["beta_ajustado_pchip_s_inverse"]:.9g} 1/s\n')
        f.write(f'Rmse PCHIP con BETA FIJO: {sens_interp:.4f} °C\n')
        f.write('AMBIENTE: DHT11 fuera del sarcofago; igualdad interior-exterior supuesta por indicacion del docente. Retardo/calibracion LM35 pendientes.\n')
        f.write('IMPORTANTE: no presentar este RMSE de calibracion como validacion independiente.\n')
        f.write('IMPORTANTE: para ensayo2 usar beta ajustado en ensayo1 SIN reajustar.\n')
    print('Archivo:',reg['ruta'])
    print('Nuevos registros:',len(reg['t_abs']),'inicio modelo=',d['inicio_real'],'s')
    print(f'Beta ensayo1: {b:.9g} 1/s, ajuste={info["ventana_ajuste_min"]}')
    print(f'RMSE global: {all_rmse:.4f} °C / con beta=0: {rmse_beta0:.3f} °C')
    print('RMSE por sensor:',np.round(sen_rmse,3))
    print('beta al variar inicio:', [(q['inicio_s'],round(q['beta'],9)) for q in inicio])
    print('beta al variar ventana:', [(q['minutos_ajuste'],round(q['beta'],9)) for q in temporal])
    print('Salida:',salida.resolve(),'graficas:',len(files))
    return info


def predecir_ensayo2(reg, p, beta, tinicio, salida, perfil_inicial_ensayo1=None):
    """Evalua ensayo 2 SIN recalibrar beta con los datos de este ensayo."""
    d=preparar(reg,tinicio)
    U,P=sim_y_pred(d,p,beta,'lineal')
    U_pchip,P_pchip=sim_y_pred(d,p,beta,'pchip')  # solo sensibilidad, mismo beta
    M=d['lm_modelo']
    err=P-M
    media_exp=media_espacial_desde_lm35(M)
    media_num=media_espacial(U,p)
    dif_exp=np.ptp(M,axis=1)
    dif_num=np.ptp(P,axis=1)
    salida=Path(salida)
    salida.mkdir(exist_ok=True,parents=True)
    guardar_tsv(salida/'prediccion_ensayo2.tsv',
                ['t_experimental_s','t_modelo_s']+
                [f'LM35_{j+1}_{tag}_C' for j in range(5) for tag in ('medido','predicho','residuo')],
                zip(d['t_modelo']+d['inicio_real'],d['t_modelo'],
                    *[v for j in range(5) for v in (M[:,j],P[:,j],err[:,j])]))
    guardar_tsv(salida/'medias_contrastes_ensayo2.tsv',
                ['t_modelo_s','media_espacial_estimada_exp_C','media_espacial_predicha_C',
                 'media_aritmetica_5_lm35_C','contraste_exp_C','contraste_predicho_C'],
                zip(d['t_modelo'],media_exp,media_num,M.mean(axis=1),dif_exp,dif_num))
    guardar_tsv(salida/'perfiles_21_nodos_ensayo2.tsv',
                ['t_modelo_s']+[f'T_nodo_{i:02d}_C' for i in range(p.n)],
                zip(d['t_modelo'],*U.T))
    rmse_j=np.sqrt(np.mean(err**2,axis=0))
    bias_j=np.mean(err,axis=0)
    windows=[]
    for lo,hi in ((0,5),(5,10),(10,20),(20,30),(30,40)):
        mask=(d['t_modelo']/60 >=lo)&(d['t_modelo']/60<hi)
        if mask.any():windows.append({'min_desde_inicio':[lo,hi],
               'rmse_C':float(np.sqrt(np.mean(err[mask]**2)))})
    out={
         'archivo_datos':reg['ruta'],
         'registros_originales':len(reg['t_abs']),
         'inicio_modelo_adoptado_t_exp_s':d['inicio_real'],
         'NOTA_inicial':'Fuentes retiradas cerca de 5 s; inicio numerico adoptado 8.001 s con margen para cerrar la caja',
         'posicion_A3_cm':float(p.x_lm35[3]*100),
         'posiciones_fuentes_ensayo2_cm':[float(100*x) for x in p.posiciones_fuentes_ensayo2_aprox],
         'beta_fijo_de_ensayo1_s_inv':beta,
         'sin_reajuste_beta':True,
         'alpha_fija_m2_s':p.alpha,
         'interpolacion_principal':'lineal_por_tramos',
         'rmse_ensayo2_C':float(np.sqrt(np.mean(err**2))),
         'rmse_por_sensor_C':rmse_j.tolist(),
         'sesgo_por_sensor_C':bias_j.tolist(),
         'rmse_pchip_con_beta_fijo_C':float(np.sqrt(np.mean((P_pchip-M)**2))),
         'media_espacial_exp_inicial_y_final_C':[float(media_exp[0]),float(media_exp[-1])],
         'media_espacial_num_inicial_y_final_C':[float(media_num[0]),float(media_num[-1])],
         'diferencia_exp_inicial_y_final_C':[float(dif_exp[0]),float(dif_exp[-1])],
         'diferencia_num_inicial_y_final_C':[float(dif_num[0]),float(dif_num[-1])],
         'rmse_por_intervalos':windows,
         'hipotesis_ambiental':'DHT11 fuera del sarcofago, temperatura interior=exterior por indicacion del docente',
         'condiciones_borde':'Neumann homogeneas en ambos extremos',
         'retardo_sensores':'No medido por separado en estos datos',
    }
    pngs=crear_figuras_prediccion(d,p,beta,U,P,salida,P_pchip=P_pchip,T0_ensayo1=perfil_inicial_ensayo1)
    out['graficas']=[Path(x).name for x in pngs]
    with (salida/'resumen_ensayo2.json').open('w',encoding='utf-8') as f:json.dump(out,f,indent=2,ensure_ascii=False)
    with (salida/'resumen_ensayo2.txt').open('w',encoding='utf-8') as f:
        f.write('ENSAYO 2: PREDICCION INDEPENDIENTE CON BETA FIJO DEL ENSAYO 1\n')
        f.write(f'Beta fijo: {beta:.12g} 1/s (NO REAJUSTADO).\n')
        f.write(f'Inicio numérico provisional t_exp={d["inicio_real"]} s.\n')
        f.write(f'RMSE: {out["rmse_ensayo2_C"]:.6g} °C\n')
        f.write(f'RMSE por sensor: {rmse_j} °C\n')
        f.write(f'Sesgo por sensor: {bias_j} °C\n')
        f.write('Revisar las hipótesis y la posición efectiva de fuentes antes de cerrar el informe.\n')
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archivo',default=str(HERE/'datos'/'ensayo1_40min.txt'))
    parser.add_argument('--inicio',type=float,default=8.0,help='Instante adoptado con caja cerrada en segundos del TXT (8 s)')
    parser.add_argument('--fit-minutos',type=float,default=None,help='Si se omite, usa los 40 min completos desde el cierre')
    parser.add_argument('--salida',default=str(HERE/'resultados'))
    parser.add_argument('--ensayo2',default=None,help='Archivo de ensayo2 (no se reajusta beta)')
    parser.add_argument('--inicio2',type=float,default=8.0)
    args=parser.parse_args()
    p=Parameters()
    if args.inicio<=5:
        print('ADVERTENCIA: la calefaccion se retiro aproximadamente en 5 s; confirmar que la caja este cerrada')
    r=cargar_txt(args.archivo)
    info=calculos_ensayo1(r,p,args.inicio,args.fit_minutos,args.salida)
    if args.ensayo2:
        r2=cargar_txt(args.ensayo2)
        d1=preparar(r,args.inicio)
        T0_ensayo1=perfil_inicial(d1['lm_modelo'][0],p,'lineal')
        out=predecir_ensayo2(r2,p,info['beta_s_inverse'],args.inicio2,
                             Path(args.salida)/'ensayo2_prediccion',T0_ensayo1)
        print('ENSAYO 2 PREDICHO CON BETA FIJO:',out)


if __name__=='__main__':main()
