"""Interfaz de consulta de portafolios. Ejecutar con streamlit run app.py."""
import pandas as pd
import streamlit as st

from modelo import construir_instancia, exacto, genetico, OBJECTIVES
from experimentos import simular, resumen_mc

st.set_page_config(page_title='Optimización de precios', layout='wide')
st.title('Optimización de portafolios de precios')
st.caption('Arca Continental · Entregable 3')

archivo = st.file_uploader('Archivo de resultados de optimización', type='csv')
if archivo is None:
    st.stop()
df = pd.read_csv(archivo)
territorios = sorted(df.territorio.unique())
elegidos = st.multiselect('Territorios', territorios, default=territorios)
objetivo = st.selectbox('Función objetivo', OBJECTIVES)
wpi = st.slider('WPI máximo (%)', 0.0, 8.0, 5.0, .05)/100
metodo = st.radio('Método', ['Exacto', 'Algoritmo genético'], horizontal=True)
semilla = st.number_input('Semilla', min_value=0, value=42, step=1)

if st.button('Obtener recomendación', type='primary'):
    if not elegidos:
        st.warning('Selecciona al menos un territorio.')
        st.stop()
    inst = construir_instancia(df,'Consulta',elegidos)
    with st.spinner('Optimizando el portafolio...'):
        res = exacto(inst,objetivo,wpi) if metodo=='Exacto' else genetico(inst,objetivo,wpi,int(semilla))
    s=res['seleccion']
    if s is None:
        st.warning(f'No se encontró una solución: {res["estado"]}')
        st.stop()
    R,Q,VS,W=inst.indicadores(s)
    c=st.columns(4)
    c[0].metric('Revenue (MXN)',f'{R:,.0f}',f'{100*(R/inst.base[0]-1):+.3f}%')
    c[1].metric('Volume (UC)',f'{Q:,.0f}',f'{100*(Q/inst.base[1]-1):+.3f}%')
    c[2].metric('Value Share',f'{100*VS:.3f}%',f'{100*(VS-inst.base[0]/inst.base[2]):+.3f} pp')
    c[3].metric('WPI',f'{100*W:.3f}%')
    st.caption(f'Estado: {res["estado"]} | Tiempo: {res["tiempo"]:.3f} s')
    st.subheader('Escenarios seleccionados')
    st.dataframe(inst.escenarios.iloc[s][['territorio','categoria','escenario','R','Q','VS']],hide_index=True)
    f=inst.preparar_filas(s)
    st.download_button('Descargar portafolio por producto',f.to_csv(index=False),'portafolio.csv')
    st.subheader('Monte Carlo: 1,000 corridas')
    mc=simular(inst,[(metodo,objetivo,s,wpi)],semilla=int(semilla))
    st.dataframe(resumen_mc(mc),hide_index=True)
    st.download_button('Descargar simulaciones',mc.to_csv(index=False),'simulaciones.csv')
    if 'historial' in res:
        st.subheader('Convergencia'); st.line_chart(res['historial'])
