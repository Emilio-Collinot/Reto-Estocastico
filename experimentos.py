"""Ejecuta el protocolo experimental y genera anexos CSV y gráficas."""
import argparse
import json
import math
import platform
import shutil
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

from modelo import construir_instancia, exacto, genetico, OBJECTIVES, KEY, GROUP

SEMILLAS = list(range(42, 72))
WPI = .05
N_MC = 1000


def registro(inst, obj, tope, resultado, metodo, semilla=None):
    s = resultado['seleccion']
    vals = inst.indicadores(s) if s is not None else [np.nan]*4
    base = [inst.base[0], inst.base[1], inst.base[0]/inst.base[2]]
    filas = inst.preparar_filas(s) if s is not None else None
    cambios = filas.precio_simulado.ne(filas.precio_base) if filas is not None else None
    return dict(instancia=inst.nombre, objetivo=obj, metodo=metodo, semilla=semilla,
        wpi_max_pct=100*tope, valor=vals[OBJECTIVES.index(obj)], revenue=vals[0], volume=vals[1],
        value_share=vals[2], wpi_pct=100*vals[3], factible=s is not None and vals[3] <= tope+1e-9,
        estado=resultado['estado'], tiempo_s=resultado['tiempo'], cota=resultado.get('cota', np.nan),
        gap_solver_pct=resultado.get('gap', np.nan), generaciones=resultado.get('generaciones', np.nan),
        variables=inst.n, restricciones=len(inst.grupos)+1, limite_s=60 if metodo=='Exacto' else np.nan,
        dRevenue_pct=100*(vals[0]/base[0]-1), dVolume_pct=100*(vals[1]/base[1]-1),
        dValueShare_pp=100*(vals[2]-base[2]),
        sku_afectados=filas.loc[cambios,'id_producto'].nunique() if filas is not None else np.nan,
        categorias_afectadas=filas.loc[cambios,'categoria'].nunique() if filas is not None else np.nan)


def detalles_instancia(inst):
    p = inst.productos
    mod = p.precio_simulado.ne(p.precio_base)
    return dict(instancia=inst.nombre, territorios=p.territorio.nunique(), categorias=p.categoria.nunique(),
        productos=p.id_producto.nunique(), productos_optimizados=p.loc[mod,'id_producto'].nunique(),
        productos_sin_cambio_en_datos=p.id_producto.nunique()-p.loc[mod,'id_producto'].nunique(),
        productos_externos_no_optimizados='desconocido', grupos=len(inst.grupos),
        escenarios=inst.n, escenarios_promedio_grupo=inst.n/len(inst.grupos),
        escenarios_promedio_categoria=inst.n/p.categoria.nunique(), variables=inst.n,
        restricciones=len(inst.grupos)+1, parametros_por_escenario=4, coeficientes_escenario=4*inst.n,
        parametros_base_y_limite=4, wpi_max_pct=100*WPI,
        combinaciones=str(math.prod(len(c) for c in inst.candidatos)),
        wpi_min_pct=100*sum(inst.wpi[c].min() for c in inst.candidatos),
        wpi_alcanzable_max_pct=100*sum(inst.wpi[c].max() for c in inst.candidatos))


def simular(inst, soluciones, n=N_MC, semilla=42):
    """Mismas realizaciones para caso base y candidatos. WPI usa volúmenes base fijos."""
    rng = np.random.default_rng(semilla)
    catalogo = inst.productos.drop_duplicates(GROUP+['id_producto']).sort_values(GROUP+['id_producto'])
    grupos = pd.MultiIndex.from_frame(catalogo[GROUP])
    g = pd.MultiIndex.from_tuples(inst.grupos).get_indexer(grupos)
    qb = catalogo.volumen_base.to_numpy()
    pb = catalogo.precio_base.to_numpy()
    log = lambda sigma, shape: rng.lognormal(-sigma**2/2, sigma, shape)
    A = log(.05,(n,len(inst.grupos)))
    E = log(.03,(n,len(qb)))
    B = np.maximum(rng.normal(1,.30,(n,len(inst.grupos))),0)
    qb_sim = qb*A[:,g]*E
    mb = inst.escenarios.groupby(GROUP).first().MB.to_numpy()
    rb = (qb_sim*pb).sum(axis=1)
    qbase = qb_sim.sum(axis=1)
    vsbase = rb/(A*mb).sum(axis=1)
    resultados = []
    for nombre, obj, s, tope in soluciones:
        f = inst.preparar_filas(s).sort_values(GROUP+['id_producto'])
        if not np.array_equal(f[GROUP+['id_producto']].to_numpy(),catalogo[GROUP+['id_producto']].to_numpy()):
            raise ValueError('El catálogo de productos del escenario no coincide con el caso base')
        q = np.maximum(qb_sim+(f.volumen_opt.to_numpy()-qb)*B[:,g],0)
        r = (q*f.precio_simulado.to_numpy()).sum(axis=1)
        v = q.sum(axis=1)
        vs = r/(A*inst.escenarios.iloc[s].M.to_numpy()).sum(axis=1)
        wpi = inst.indicadores(s)[3]
        objetivo = {'Revenue':r,'Volume':v,'ValueShare':vs}[obj]
        resultados.append(pd.DataFrame(dict(instancia=inst.nombre, portafolio=nombre, objetivo=obj,
            corrida=np.arange(1,n+1), valor=objetivo, revenue=r, volume=v, value_share=vs,
            dRevenue_pct=100*(r/rb-1), dVolume_pct=100*(v/qbase-1), dValueShare_pp=100*(vs-vsbase),
            wpi_pct=100*wpi, factible=wpi<=tope+1e-9)))
    return pd.concat(resultados,ignore_index=True)


def resumen_mc(mc):
    filas=[]
    for (inst,port,obj),d in mc.groupby(['instancia','portafolio','objetivo']):
        for col in ['valor','revenue','volume','value_share','dRevenue_pct','dVolume_pct','dValueShare_pp']:
            x=d[col]; margen=1.96*x.std()/np.sqrt(len(x))
            filas.append(dict(instancia=inst,portafolio=port,objetivo=obj,indicador=col,n=len(x),
                media=x.mean(),desv=x.std(),min=x.min(),max=x.max(),ic95_inf=x.mean()-margen,
                ic95_sup=x.mean()+margen,p5=x.quantile(.05),p95=x.quantile(.95),
                p_factible=d.factible.mean(),p_wpi=d.factible.mean(),p_revenue_mejora=(d.dRevenue_pct>0).mean(),
                p_perder_volumen_2=(d.dVolume_pct< -2).mean(),p_share_mejora=(d.dValueShare_pp>0).mean()))
    return pd.DataFrame(filas)


def resumen_ag(runs):
    filas=[]
    for (inst,obj),d in runs.groupby(['instancia','objetivo']):
        f=d[d.factible]; x=f.valor
        filas.append(dict(instancia=inst,objetivo=obj,n=len(d),mejor=x.max(),peor=x.min(),promedio=x.mean(),
            mediana=x.median(),desv=x.std(),cv_pct=100*x.std()/abs(x.mean()),tiempo_promedio_s=d.tiempo_s.mean(),
            mejor_tiempo_s=d.tiempo_s.min(),factibles_pct=100*d.factible.mean(),wpi_promedio_pct=f.wpi_pct.mean()))
    return pd.DataFrame(filas)


def guardar_graficas(out, runs, historiales, sensibilidad, exactos, mc, instancias):
    plt.style.use('seaborn-v0_8-whitegrid')
    def guardar(nombre):
        plt.tight_layout(); plt.savefig(out/nombre,dpi=170); plt.close()
    # Cambios relativos al caso base para hacer comparables las instancias.
    fig,ax=plt.subplots()
    for i,h in enumerate(historiales):
        if h['instancia']=='I3' and h['objetivo']=='Revenue':
            ax.plot(h['historial'],alpha=.3,color='#185c88')
    ax.set(xlabel='Generación',ylabel='Revenue (MXN)',title='Convergencia: 30 ejecuciones, I3'); guardar('convergencia.png')
    fig,ax=plt.subplots()
    ax.boxplot([runs[(runs.instancia==i)&(runs.objetivo=='Revenue')].dRevenue_pct for i in instancias],tick_labels=list(instancias))
    ax.set(ylabel='Cambio de Revenue (%)',title='Distribución de las 30 ejecuciones por instancia'); guardar('boxplot.png')
    fig,ax=plt.subplots()
    for obj in OBJECTIVES:
        d=sensibilidad[(sensibilidad.objetivo==obj)&sensibilidad.factible]
        col={'Revenue':'dRevenue_pct','Volume':'dVolume_pct','ValueShare':'dValueShare_pp'}[obj]
        ax.plot(d.wpi_max_pct,d[col],marker='o',label=obj+(' (pp)' if obj=='ValueShare' else ' (%)'))
    ax.set(xlabel='WPI máximo (%)',ylabel='Cambio vs caso base',title='Sensibilidad al WPI'); ax.legend(); guardar('wpi_objetivo.png')
    fig,ax=plt.subplots()
    ex=exactos.groupby('variables').tiempo_s.mean(); ag=runs.groupby('variables').tiempo_s.mean()
    ax.plot(ex.index,ex.values,'o-',label='Exacto'); ax.plot(ag.index,ag.values,'o-',label='Genético')
    ax.set(xlabel='Variables binarias',ylabel='Tiempo promedio (s)',title='Escalabilidad'); ax.legend(); guardar('escalabilidad.png')
    fig,ax=plt.subplots()
    x=np.arange(len(instancias)); ej=exactos[exactos.objetivo=='Revenue'].set_index('instancia').reindex(instancias)
    g=runs[runs.objetivo=='Revenue'].groupby('instancia').dRevenue_pct.mean().reindex(instancias)
    ax.bar(x-.18,ej.dRevenue_pct,.36,label='Exacto'); ax.bar(x+.18,g,.36,label='AG promedio')
    ax.set(xticks=x,xticklabels=list(instancias),ylabel='Cambio de Revenue (%)',title='Comparación de métodos'); ax.legend(); guardar('comparacion.png')
    fig,ax=plt.subplots()
    for obj in OBJECTIVES:
        d=mc[(mc.instancia=='I3')&(mc.portafolio==f'Exacto_{obj}')]
        if len(d): ax.hist(d.dRevenue_pct,bins=30,alpha=.5,label=obj)
    ax.set(xlabel='Cambio de Revenue (%)',ylabel='Frecuencia',title='Monte Carlo: 1,000 simulaciones por portafolio'); ax.legend(); guardar('montecarlo.png')
    fig,ax=plt.subplots()
    d=exactos[exactos.instancia=='I3'].set_index('objetivo').reindex(OBJECTIVES)
    d[['dRevenue_pct','dVolume_pct','dValueShare_pp']].plot.bar(ax=ax)
    ax.set(ylabel='Cambio frente al caso base (% o pp)',title='Portafolios candidatos de I3'); ax.tick_params(axis='x',rotation=0); guardar('portafolios.png')


def ejecutar(archivo, transferencias, salida, semillas=SEMILLAS):
    out=Path(salida); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(archivo)
    territorios=sorted(df.territorio.unique())
    instancias={'I1':construir_instancia(df,'I1',territorios[:1]),
                'I2':construir_instancia(df,'I2',territorios[:3]),'I3':construir_instancia(df,'I3')}
    pd.DataFrame([detalles_instancia(i) for i in instancias.values()]).to_csv(out/'instancias.csv',index=False)
    exactos=[]; runs=[]; historiales=[]; selecciones=[]; mcs=[]; mejores={}
    for nombre,inst in instancias.items():
        candidatos=[]
        for obj in OBJECTIVES:
            print(f'{nombre} {obj}: modelo exacto y {len(semillas)} ejecuciones AG',flush=True)
            ex=exacto(inst,obj,WPI); exactos.append(registro(inst,obj,WPI,ex,'Exacto'))
            if ex['seleccion'] is not None:
                candidatos.append((f'Exacto_{obj}',obj,ex['seleccion'],WPI))
                mejores[nombre,obj]=ex['seleccion']
            mejor=None; mejor_val=-np.inf
            for seed in semillas:
                r=genetico(inst,obj,WPI,seed); fila=registro(inst,obj,WPI,r,'AG',seed)
                runs.append(fila)
                historiales.append(dict(instancia=nombre,objetivo=obj,semilla=seed,historial=r['historial']))
                if fila['factible'] and fila['valor']>mejor_val:
                    mejor_val,mejor=fila['valor'],r['seleccion']
            if mejor is not None: candidatos.append((f'AG_{obj}',obj,mejor,WPI))
        for port,obj,s,_ in candidatos:
            t=inst.escenarios.iloc[s][KEY+['R','Q','M','D']].copy(); t.insert(0,'portafolio',port); t.insert(0,'instancia',nombre)
            selecciones.append(t)
        mcs.append(simular(inst,candidatos))
    ex=pd.DataFrame(exactos); ag=pd.DataFrame(runs); hist=pd.DataFrame([dict(instancia=h['instancia'],objetivo=h['objetivo'],semilla=h['semilla'],generacion=i,valor=v) for h in historiales for i,v in enumerate(h['historial'])]); mc=pd.concat(mcs,ignore_index=True)
    ex.to_csv(out/'exactos.csv',index=False); ag.to_csv(out/'ejecuciones_ag.csv',index=False); hist.to_csv(out/'convergencia.csv',index=False)
    res=resumen_ag(ag); res.to_csv(out/'resumen_ag.csv',index=False)
    comp=[]
    for _,e in ex.iterrows():
        a=res[(res.instancia==e.instancia)&(res.objetivo==e.objetivo)].iloc[0]
        gap=100*abs(e.valor-a.mejor)/abs(e.valor)
        comp.extend([dict(instancia=e.instancia,objetivo=e.objetivo,metodo='Exacto',mejor=e.valor,promedio=np.nan,wpi=e.wpi_pct,gap_pct=e.gap_solver_pct,tiempo_s=e.tiempo_s,factibles_pct=100*e.factible),
            dict(instancia=e.instancia,objetivo=e.objetivo,metodo='AG',mejor=a.mejor,promedio=a.promedio,wpi=a.wpi_promedio_pct,gap_pct=gap,tiempo_s=a.tiempo_promedio_s,factibles_pct=a.factibles_pct)])
    pd.DataFrame(comp).to_csv(out/'comparacion.csv',index=False)
    pd.concat(selecciones).to_csv(out/'escenarios_seleccionados.csv',index=False)
    mc.to_csv(out/'simulaciones.csv',index=False); resumen_mc(mc).to_csv(out/'resumen_montecarlo.csv',index=False)
    # Estimación de cardinalidad factible con 1,000,000 de portafolios uniformes.
    inst=instancias['I3']; rng=np.random.default_rng(42); muestra=np.zeros(1_000_000)
    for c in inst.candidatos: muestra+=rng.choice(inst.wpi[c],len(muestra))
    total=math.prod(len(c) for c in inst.candidatos); sens=[]; sens_ag=[]
    for cap in [-.0001,0,.0001,.005,.01,.02,.03,.04,.05,.0732]:
        prob=(muestra<=cap+1e-12).mean()
        for obj in OBJECTIVES:
            r=exacto(inst,obj,cap); f=registro(inst,obj,cap,r,'Exacto')
            f['fraccion_factible_muestra']=prob; f['combinaciones_factibles_estimadas']=float(total)*prob
            f['combinaciones_cota_superior_95_si_cero']=float(total)*(1-0.05**(1/len(muestra))) if prob==0 else np.nan
            if cap>=-1e-12 and cap<=1e-12:
                f['combinaciones_factibles_estimadas']=math.prod(np.count_nonzero(np.abs(inst.wpi[c])<1e-12) for c in inst.candidatos)
            if r['seleccion'] is not None and f['factible']:
                sim=simular(inst,[('sensibilidad',obj,r['seleccion'],cap)])
                f['revenue_esperado']=sim.revenue.mean()
            f['n_muestra']=len(muestra); sens.append(f)
            if obj=='Revenue':
                print(f'Sensibilidad Revenue, WPI máximo {cap*100:g}%: {len(semillas)} ejecuciones AG',flush=True)
                for seed in semillas:
                    a=genetico(inst,obj,cap,seed); fila=registro(inst,obj,cap,a,'AG',seed)
                    fila['gap_pct']=100*abs(f['valor']-fila['valor'])/abs(f['valor']) if f['factible'] and fila['factible'] else np.nan
                    sens_ag.append(fila)
    sens=pd.DataFrame(sens); sens.to_csv(out/'sensibilidad_wpi.csv',index=False)
    pd.DataFrame(sens_ag).to_csv(out/'sensibilidad_ag.csv',index=False)
    resumen_sens=pd.DataFrame(sens_ag).groupby('wpi_max_pct').agg(n=('semilla','size'),factibles=('factible','mean'),
        mejor=('valor','max'),promedio=('valor','mean'),desv=('valor','std'),gap_promedio_pct=('gap_pct','mean'),
        tiempo_promedio_s=('tiempo_s','mean')).reset_index()
    resumen_sens.to_csv(out/'sensibilidad_ag_resumen.csv',index=False)
    # Recomendación equilibrada: maximizar participación con WPI <= 5%.
    s=mejores['I3','ValueShare']; f=inst.preparar_filas(s)
    f['revenue_estimado']=f.precio_simulado*f.volumen_opt
    f[KEY+['id_producto','precio_base','precio_simulado','volumen_base','volumen_opt','revenue_estimado']].to_csv(out/'portafolio_final.csv',index=False)
    if transferencias:
        tr=pd.read_csv(transferencias); vtm=[c for c in tr if c.startswith('vtm_')]
        tr=tr.merge(inst.escenarios.iloc[s][KEY],on=KEY,validate='one_to_one')
        tr[KEY+vtm].to_csv(out/'transferencias_final.csv',index=False)
    registrar_entorno(out, semillas)
    guardar_graficas(out,ag,historiales,sens,ex,mc,list(instancias))


def registrar_entorno(out, semillas):
    entorno=dict(sistema=platform.platform(),procesador=platform.processor() or platform.machine(),nucleos_logicos=os.cpu_count(),
        almacenamiento_total_GB=shutil.disk_usage(out).total/1e9,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        semillas=semillas,poblacion=200,generaciones_max=500,paciencia=100,cruza=.9,mutacion='1/G',torneo=3,elite=5,
        penalizacion=1000,n_montecarlo=N_MC,semilla_mc=42,sigma_mercado=.05,sigma_producto=.03,sigma_respuesta=.30)
    if Path('/proc/meminfo').exists(): entorno['memoria_RAM_GB']=int(Path('/proc/meminfo').read_text().splitlines()[0].split()[1])*1024/1e9
    if Path('/proc/cpuinfo').exists():
        for ln in Path('/proc/cpuinfo').read_text().splitlines():
            if ln.startswith('model name'): entorno['procesador']=ln.split(':',1)[1].strip(); break
    if shutil.which('lscpu'):
        import subprocess
        try:
            campos=json.loads(subprocess.check_output(['lscpu','-J'],text=True,stderr=subprocess.DEVNULL))['lscpu']
            entorno['cpu_detalles']={x['field']:x['data'] for x in campos if x['field'] in ['Socket(s):','Core(s) per socket:','Thread(s) per core:','CPU max MHz:','CPU MHz:','Hypervisor vendor:']}
        except (subprocess.CalledProcessError, ValueError, KeyError, OSError):
            entorno['cpu_detalles']='No disponibles en el entorno virtual'
    (out/'parametros.json').write_text(json.dumps(entorno,indent=2,ensure_ascii=False),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archivo'); p.add_argument('--transferencias'); p.add_argument('--salida',default='resultados')
    a=p.parse_args(); ejecutar(a.archivo,a.transferencias,a.salida)
