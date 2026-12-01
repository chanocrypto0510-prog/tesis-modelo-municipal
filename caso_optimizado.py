from itertools import combinations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


CATS = ['Capacitación', 'Soporte y sistemas', 'Equipos y comunicaciones']
SCORE = ['prioridad_capacitacion', 'prioridad_soporte', 'prioridad_equipos']
DATA = ['datos_capacitacion_suficientes', 'datos_soporte_suficientes', 'datos_equipos_suficientes']


def vertices(limits, saldo, limited):
    """Vértices del mismo sistema lineal, escalado para evitar inestabilidad numérica."""
    scale = max(float(saldo), max(limits), 1.0)
    A = np.vstack((-np.eye(3), np.eye(3), np.ones((1, 3))))
    b = np.r_[np.zeros(3), np.asarray(limits) / scale, saldo / scale]
    if limited:
        A = np.vstack((A, [0, -1, 1])); b = np.r_[b, 0.0]
    points = [np.zeros(3)]
    for indices in combinations(range(len(b)), 3):
        matrix = A[list(indices)]
        if abs(np.linalg.det(matrix)) < 1e-10:
            continue
        x = np.linalg.solve(matrix, b[list(indices)])
        if np.all(A @ x <= b + 1e-9) and not any(np.linalg.norm(x-p) < 1e-8 for p in points):
            points.append(x)
    return np.array(points) * scale, A, b, scale


def graph_3d(limits, saldo, limited, solution):
    pts, A, b, scale = vertices(limits, saldo, limited)
    norm = pts / scale
    rank = np.linalg.matrix_rank(norm - norm[0], tol=1e-8)
    fig = go.Figure()
    if rank >= 2:
        faces = []
        if rank == 3:
            for row, bound in zip(A, b):
                ids = np.where(np.abs(norm @ row - bound) < 1e-8)[0]
                if len(ids) >= 3:
                    faces.append(ids)
        else:
            faces = [np.arange(len(pts))]
        for ids in faces:
            p = norm[ids]; center = p.mean(axis=0)
            _, _, vh = np.linalg.svd(p - center, full_matrices=False)
            angles = np.arctan2((p-center) @ vh[1], (p-center) @ vh[0])
            ids = ids[np.argsort(angles)]
            for k in range(1, len(ids)-1):
                tri = pts[[ids[0], ids[k], ids[k+1]]]
                fig.add_trace(go.Mesh3d(x=tri[:, 0], y=tri[:, 1], z=tri[:, 2], i=[0], j=[1], k=[2], color='#419bdb', opacity=.25, hoverinfo='skip', showlegend=False))
    if rank == 1:
        direction = np.linalg.svd(norm-norm[0], full_matrices=False)[2][0]
        ordered = pts[np.argsort(norm @ direction)]
        fig.add_trace(go.Scatter3d(x=ordered[:, 0], y=ordered[:, 1], z=ordered[:, 2], mode='lines', line=dict(color='#55b9ff', width=8), name='Región factible'))
    fig.add_trace(go.Scatter3d(x=pts[:,0], y=pts[:,1], z=pts[:,2], mode='markers', marker=dict(size=3, color='#55b9ff'), name='Vértices factibles'))
    fig.add_trace(go.Scatter3d(x=[solution[0]], y=[solution[1]], z=[solution[2]], mode='markers', marker=dict(size=8, color='#ff4b4b', symbol='diamond'), name='Solución del modelo', hovertemplate='Capacitación: S/ %{x:,.2f}<br>Soporte: S/ %{y:,.2f}<br>Equipos: S/ %{z:,.2f}<extra></extra>'))
    fig.update_layout(height=650, scene=dict(xaxis_title='Capacitación (S/)', yaxis_title='Soporte y sistemas (S/)', zaxis_title='Equipos y comunicaciones (S/)', aspectmode='cube'), margin=dict(l=0,r=0,t=20,b=0))
    return fig, rank


def show(base, result, detail):
    st.subheader('Esta sería la forma más optimizada de usar el saldo disponible')
    st.caption('Seleccione un año y una municipalidad. Estos filtros son independientes de los filtros laterales.')
    cols = st.columns(4)
    year = cols[0].selectbox('Año', sorted(result.anio.dropna().astype(int).unique()), index=None, placeholder='Seleccione un año', key='caso_year')
    if year is None:
        st.info('Seleccione un año para comenzar.'); return
    frame = result[result.anio == year]
    dept = cols[1].selectbox('Departamento', sorted(frame.Departamento.dropna().unique()), index=None, placeholder='Busque un departamento', key='caso_dept')
    if dept is None: return
    frame = frame[frame.Departamento == dept]
    province = cols[2].selectbox('Provincia', sorted(frame.Provincia.dropna().unique()), index=None, placeholder='Busque una provincia', key='caso_province')
    if province is None: return
    frame = frame[frame.Provincia == province]
    labels = frame.set_index('idmunici')['municipalidad_mef'].to_dict()
    ids = sorted(labels, key=lambda key: labels[key])
    mun = cols[3].selectbox('Municipalidad', ids, index=None, placeholder='Busque una municipalidad', format_func=lambda x: labels.get(x, x), key='caso_mun')
    if mun is None: return
    case = frame[frame.idmunici == mun].iloc[0]
    source = base[(base.anio == year) & (base.idmunici == mun)].iloc[0]
    year_data = base[base.anio == year]
    rows = detail[(detail.anio == year) & (detail.idmunici == mun)].set_index('categoria').reindex(CATS)
    scores = np.array([float(case[s]) if pd.notna(case[s]) else 0 for s in SCORE])
    balances = rows.saldo_categoria.fillna(0).clip(lower=0).to_numpy(float)
    saldo = float(case.saldo_ejecucion)
    eligible = np.array([bool(source[d]) for d in DATA]) & (scores > 0)
    limits = np.where(eligible, np.minimum(balances, .70*saldo), 0)
    proposed = rows.monto_propuesto.fillna(0).to_numpy(float)
    limited = bool(source.brecha_conectividad_limitada)
    fmt = lambda x: 'No disponible' if pd.isna(x) else f'{x:.2%}'
    cash = lambda x: f'S/ {float(x):,.2f}'
    st.markdown(f'**Caso analizado:** {labels[mun]} · {year}')
    st.markdown('#### 1. Datos presupuestales')
    a,b,c,d=st.columns(4)
    a.metric('PIM', cash(case.pim)); b.metric('Gasto devengado',cash(case.devengado)); c.metric('Ejecución',fmt(case.devengado/case.pim if case.pim else np.nan)); d.metric('Saldo no ejecutado',cash(saldo))
    st.markdown('#### 2. Capacidad institucional y umbrales')
    st.dataframe(pd.DataFrame([['Personal técnico (PT)',fmt(case.pt),fmt(year_data.pt.median())+' · mediana anual'],['Gestión administrativa (GA)',fmt(case.ga),'Componente del CI'],['Capacidad tecnológica (CT)',fmt(case.ct),'Componente del CI'],['Capacidad institucional (CI)',fmt(case.ci_municipal),fmt(year_data.ci_municipal.quantile(.25))+' · primer cuartil anual'],['Ejecución presupuestal',fmt(case.devengado/case.pim if case.pim else np.nan),fmt((year_data.devengado/year_data.pim).replace([np.inf,-np.inf],0).fillna(0).quantile(.25))+' · primer cuartil anual'],['PIM',cash(case.pim),cash(year_data.pim.median())+' · mediana anual']],columns=['Indicador','Valor del caso','Referencia']),hide_index=True,use_container_width=True)
    st.caption('Los umbrales comparan el caso con los registros del mismo año. Un dato faltante no demuestra ausencia de brechas.')
    st.markdown('#### 3. Puntajes de prioridad')
    out=pd.DataFrame({'Categoría':CATS,'Puntaje':scores,'Saldo en categoría':balances,'Límite factible':limits,'Monto propuesto':proposed})
    st.dataframe(out.sort_values('Puntaje',ascending=False).style.format({'Puntaje':'{:.3f}','Saldo en categoría':cash,'Límite factible':cash,'Monto propuesto':cash}),hide_index=True,use_container_width=True)
    with st.expander('Ver cómo se calculó cada puntaje'):
        med=year_data.pt.median(); pt=case.pt; exe=case.devengado/case.pim if case.pim else 0
        qexe=(year_data.devengado/year_data.pim).replace([np.inf,-np.inf],0).fillna(0).quantile(.25); qci=year_data.ci_municipal.quantile(.25)
        gap=max(0,(med-pt)/med) if pd.notna(pt) and pd.notna(med) and med else 0
        low=exe<qexe; relevant=low and case.pim>=year_data.pim.median(); lowci=pd.notna(case.ci_municipal) and case.ci_municipal<qci
        op=case.computadoras_operativas; online=case.computadoras_con_internet; staff=case.personal_total
        conn=max(0,1-online/op) if pd.notna(op) and op>0 and pd.notna(online) else 0
        eq=max(0,1-op/staff) if pd.notna(op) and pd.notna(staff) and staff>0 else 0
        st.write(f'**Capacitación:** brecha PT {gap:.3f} + ejecución baja {0.25*low:.2f} + PIM relevante y ejecución baja {0.50*relevant:.2f} + CI baja {0.50*lowci:.2f} = **{scores[0]:.3f}**.')
        st.write(f'**Soporte y sistemas:** brecha de conectividad {conn:.3f} + conectividad limitada {0.50*limited:.2f} + CI baja {0.25*lowci:.2f} = **{scores[1]:.3f}**.')
        st.write(f'**Equipos y comunicaciones:** brecha de equipos {eq:.3f}; puntaje aplicado **{scores[2]:.3f}**. La protección de equipos puede reducirlo a cero.')
        st.caption(f'Datos: personal total {staff}, técnico {case.personal_tecnico}, equipos operativos {op}, con internet {online}.')
    st.markdown('#### 4. Función objetivo')
    st.write('Busca maximizar la suma de cada monto propuesto multiplicado por el puntaje de su categoría, respetando las restricciones.')
    st.code('Max Z = pCap × xCap + pSop × xSop + pEq × xEq\n'+f'Max Z = {scores[0]:.3f} × xCap + {scores[1]:.3f} × xSop + {scores[2]:.3f} × xEq', language=None)
    st.caption(f'Valor objetivo con puntajes completos: {np.dot(scores, proposed):,.2f} unidades ponderadas. Se muestran coeficientes redondeados.')
    st.markdown('#### 5. Restricciones del caso')
    st.write(f'Cada monto debe ser no negativo; su suma no puede superar {cash(saldo)}. El límite por categoría es el menor entre su saldo y el 70% del saldo municipal ({cash(.70*saldo)}), siempre que tenga puntaje positivo y datos mínimos.')
    st.write('**Conectividad:** '+('activa; Equipos ≤ Soporte porque menos del 50% de equipos operativos tiene internet.' if limited else 'no se activa la restricción Equipos ≤ Soporte en este caso.'))
    if bool(case.senal_desalineacion_capacidad): st.write('**Protección de equipos:** activa; el puntaje y límite de Equipos se fijan en cero por la señal combinada.')
    for i,cat in enumerate(CATS):
        if not eligible[i] or limits[i] <= 0: st.caption(f'{cat}: sin asignación habilitada por puntaje cero, datos mínimos insuficientes o saldo de categoría nulo.')
    st.markdown('#### 6. Resultado de la asignación')
    x,y=st.columns(2); x.metric('Saldo priorizado',cash(case.monto_propuesto_total)); y.metric('Saldo para revisión',cash(case.saldo_no_recomendado))
    st.caption('La tabla del paso 3 muestra el monto propuesto para cada categoría. Priorizado + saldo para revisión conserva el saldo municipal.')
    st.markdown('#### 7. Gráfico de programación lineal en 3D')
    fig, rank=graph_3d(limits,saldo,limited,proposed)
    st.plotly_chart(fig,use_container_width=True)
    kinds={3:'un volumen tridimensional',2:'un plano',1:'una línea',0:'un punto'}
    st.info(f'La región factible forma {kinds[rank]}. Los límites de categoría, el saldo municipal y la regla de conectividad determinan su forma; los ejes con límite cero impiden variar esa categoría. El rombo rojo es la solución del modelo.')
    st.caption('Los ejes usan escalas visuales independientes; gire el gráfico para examinarlo. Es una propuesta simulada, no gasto ejecutado.')
