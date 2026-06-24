import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración de la página (Debe ser la primera línea de Streamlit)
st.set_page_config(page_title="LaLiga AI Analytics", page_icon="⚽", layout="wide")

# --- 1. CARGA DE DATOS Y MODELO EN CACHÉ ---
# --- NUEVA FUNCIÓN: CARGAR GOLES REALES SIN ESCALAR ---


@st.cache_data
def get_goles_reales():
    df_limpio = pd.read_csv('laliga_limpio_20_26.csv').replace('Ath Madrid', 'At Madrid')
    temp_actual = df_limpio['Season'].max()
    df_temp = df_limpio[df_limpio['Season'] == temp_actual]
    
    equipos = sorted(pd.concat([df_limpio['HomeTeam'], df_limpio['AwayTeam']]).unique())
    goles_reales = {}
    
    for equipo in equipos:
        gf = df_temp[df_temp['HomeTeam'] == equipo]['FTHG'].sum() + df_temp[df_temp['AwayTeam'] == equipo]['FTAG'].sum()
        gc = df_temp[df_temp['HomeTeam'] == equipo]['FTAG'].sum() + df_temp[df_temp['AwayTeam'] == equipo]['FTHG'].sum()
        partidos = len(df_temp[(df_temp['HomeTeam'] == equipo) | (df_temp['AwayTeam'] == equipo)])
        
        if partidos > 0:
            goles_reales[equipo] = {'GF_promedio': gf/partidos, 'GC_promedio': gc/partidos}
        else:
            goles_reales[equipo] = {'GF_promedio': 1.2, 'GC_promedio': 1.2}
            
    return goles_reales

medias_goles = get_goles_reales()
# Usamos @st.cache_data para que no recargue el CSV cada vez que haces clic
@st.cache_data
def load_data():
    df = pd.read_csv('laliga_features.csv')
    # Reemplazar 'Ath Madrid' por 'At Madrid' en todo el DataFrame
    df = df.replace('Ath Madrid', 'At Madrid')
    return df

@st.cache_resource
def load_model():
    modelo = joblib.load('mejor_modelo_laliga.pkl')
    # Extraer el modelo real si es un Pipeline
    if hasattr(modelo, 'steps'):
        return modelo.steps[-1][1]
    return modelo

df = load_data()
modelo = load_model()

@st.cache_data
def get_adn_historico(df_features):
    # Calculamos el promedio de todas las temporadas excepto la actual para el ADN
    equipos = sorted(pd.concat([df_features['HomeTeam'], df_features['AwayTeam']]).unique())
    adn = {}
    
    cols_home = [c for c in df_features.columns if c.startswith('Home_')]
    cols_away = [c for c in df_features.columns if c.startswith('Away_')]
    
    for eq in equipos:
        # ADN como Local
        df_h = df_features[df_features['HomeTeam'] == eq]
        # ADN como Visitante
        df_a = df_features[df_features['AwayTeam'] == eq]
        
        adn[eq] = {
            'Local': df_h[cols_home].mean().values,
            'Visitante': df_a[cols_away].mean().values
        }
    return adn

adn_equipos = get_adn_historico(df)
# --- FUNCIÓN PARA EXTRAER EL ESTADO DE FORMA ACTUAL ---
@st.cache_data
def get_estado_actual(df_features):
    equipos = sorted(pd.concat([df_features['HomeTeam'], df_features['AwayTeam']]).unique())
    estado = {}
    for eq in equipos:
        last_home = df_features[df_features['HomeTeam'] == eq].sort_values('Date').tail(1)
        last_away = df_features[df_features['AwayTeam'] == eq].sort_values('Date').tail(1)
        
        if not last_home.empty and not last_away.empty:
            if last_home['Date'].values[0] > last_away['Date'].values[0]:
                last_match = last_home
                is_home = True
            else:
                last_match = last_away
                is_home = False
        elif not last_home.empty:
            last_match = last_home; is_home = True
        else:
            last_match = last_away; is_home = False
            
        if is_home:
            cols = [c for c in df_features.columns if c.startswith('Home_')]
        else:
            cols = [c for c in df_features.columns if c.startswith('Away_')]
            
        estado[eq] = last_match[cols].iloc[0].values
    return estado

estado_equipos = get_estado_actual(df)

# Extraer los 20 equipos actuales para los desplegables
equipos_actuales = sorted(df['HomeTeam'].unique())

# --- 2. MENÚ LATERAL (SIDEBAR) ---
st.sidebar.title("⚽ Sport-Performance Analytics")
st.sidebar.markdown("### Menú de Navegación")
opcion = st.sidebar.radio("Ir a:", 
    ["1. Panel General", 
     "2. Predicción de Partidos", 
     "3. Comparador de Equipos", 
     "4. Explicabilidad del Modelo", 
     "5. Simulación de Temporada",
     "6. Chatbot IA"]
)

# --- 3. SECCIONES DE LA APP ---

# SECCIÓN 1: PANEL GENERAL
if opcion == "1. Panel General":
    st.title("📊 Panel General de LaLiga")
    st.write("Resumen estadístico de las temporadas analizadas y rendimiento del modelo predictivo.")
    
    @st.cache_data
    def load_raw_data():
        df_limpio = pd.read_csv('laliga_limpio_20_26.csv')
        # Reemplazar también en el archivo de datos limpios
        df_limpio = df_limpio.replace('Ath Madrid', 'At Madrid')
        return df_limpio
        
    df_limpio = load_raw_data()
    
    # --- KPIs GLOBALES ---
    col1, col2, col3 = st.columns(3)
    col1.metric("📅 Partidos Analizados", len(df_limpio))
    goles_totales = df_limpio['FTHG'].sum() + df_limpio['FTAG'].sum()
    col2.metric("⚽ Goles Totales", int(goles_totales))
    col3.metric("🎯 Precisión del Modelo", "50.1%", "Regresión Logística")
    
    st.markdown("---")
    
    # --- ANÁLISIS DEL FACTOR CANCHA ---
    st.markdown("### 🏟️ El Peso del Factor Campo")
    st.write("Distribución histórica de los resultados finales en LaLiga:")
    
    vic_locales = (df_limpio['FTR'] == 'H').mean() * 100
    empates = (df_limpio['FTR'] == 'D').mean() * 100
    vic_visitantes = (df_limpio['FTR'] == 'A').mean() * 100
    
    col_fc1, col_fc2, col_fc3 = st.columns(3)
    col_fc1.metric("Victorias Locales", f"{vic_locales:.1f}%")
    col_fc2.metric("Empates", f"{empates:.1f}%")
    col_fc3.metric("Victorias Visitantes", f"{vic_visitantes:.1f}%")
    
    st.markdown("---")
    st.markdown("### 🏆 Récords Históricos (Promedios por Partido)")
    
    # --- CÁLCULOS ESTADÍSTICOS AVANZADOS ---
    partidos_jugados = df_limpio['HomeTeam'].value_counts() + df_limpio['AwayTeam'].value_counts()
    
    # 1. Goles
    goles_favor = df_limpio.groupby('HomeTeam')['FTHG'].sum() + df_limpio.groupby('AwayTeam')['FTAG'].sum()
    goles_contra = df_limpio.groupby('HomeTeam')['FTAG'].sum() + df_limpio.groupby('AwayTeam')['FTHG'].sum()
    media_goles_favor = (goles_favor / partidos_jugados).dropna()
    media_goles_contra = (goles_contra / partidos_jugados).dropna()
    
    # 2. Tiros a Puerta (Ofensiva)
    tiros_puerta = df_limpio.groupby('HomeTeam')['HST'].sum() + df_limpio.groupby('AwayTeam')['AST'].sum()
    media_tiros = (tiros_puerta / partidos_jugados).dropna()
    
    # 3. Tarjetas (Dureza: Amarillas + Rojas)
    tarjetas = df_limpio.groupby('HomeTeam')['HY'].sum() + df_limpio.groupby('AwayTeam')['AY'].sum() + \
               df_limpio.groupby('HomeTeam')['HR'].sum() + df_limpio.groupby('AwayTeam')['AR'].sum()
    media_tarjetas = (tarjetas / partidos_jugados).dropna()
    
    # --- MOSTRAR LOS 4 MEJORES/PEORES EQUIPOS ---
    col4, col5 = st.columns(2)
    col4.metric(f"🔥 Más Goleador", f"{media_goles_favor.idxmax()}", f"{media_goles_favor.max():.2f} goles/partido")
    col5.metric(f"🛡️ Menos Goleado", f"{media_goles_contra.idxmin()}", f"{media_goles_contra.min():.2f} goles/partido", delta_color="inverse")
    
    col6, col7 = st.columns(2)
    col6.metric(f"🎯 Más Ofensivo (Tiros a puerta)", f"{media_tiros.idxmax()}", f"{media_tiros.max():.2f} tiros/partido")
    col7.metric(f"🟨 Equipo más Amonestado", f"{media_tarjetas.idxmax()}", f"{media_tarjetas.max():.2f} tarjetas/partido", delta_color="inverse")
    
    st.markdown("---")
    st.write("**Últimos 5 partidos registrados en la base de datos:**")
    st.dataframe(df_limpio[['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']].tail(5), use_container_width=True)

# SECCIÓN 2: PREDICCIÓN DE PARTIDOS
elif opcion == "2. Predicción de Partidos":
    st.title("🔮 Predicción Inteligente de Partidos")
    st.write("Selecciona el enfoque y los equipos para simular el enfrentamiento.")
    
    # 1. Selector de Lógica
    enfoque = st.radio("Enfoque del análisis:", 
                       ["Racha Reciente (Últimos 5 partidos)", "ADN Histórico (Jerarquía estable)"],
                       horizontal=True)

    col1, col2 = st.columns(2)
    with col1:
        local = st.selectbox("Selecciona Equipo Local:", equipos_actuales, 
                             index=equipos_actuales.index('Real Madrid') if 'Real Madrid' in equipos_actuales else 0)
    with col2:
        visitante = st.selectbox("Selecciona Equipo Visitante:", equipos_actuales, 
                                 index=equipos_actuales.index('Barcelona') if 'Barcelona' in equipos_actuales else 1)
        
    if st.button("Simular Partido", type="primary", use_container_width=True):
        if local == visitante:
            st.error("¡Un equipo no puede jugar contra sí mismo!")
        else:
            # Seleccionar estadísticas según el enfoque elegido
            if "Racha" in enfoque:
                stats_local = estado_equipos[local]
                stats_visitante = estado_equipos[visitante]
            else:
                stats_local = adn_equipos[local]['Local']
                stats_visitante = adn_equipos[visitante]['Visitante']
            
            # 2. Predicción 1X2
            fila_partido = np.concatenate([stats_local, stats_visitante]).reshape(1, -1)
            nombres_columnas = modelo.feature_names_in_
            fila_df = pd.DataFrame(fila_partido, columns=nombres_columnas)
            
            probs = modelo.predict_proba(fila_df)[0]
            prob_local, prob_empate, prob_visitante = float(probs[0]), float(probs[1]), float(probs[2])
            
            # 3. Cálculo de Marcador Exacto (Poisson con datos reales)
            from collections import Counter
            xg_local = (medias_goles[local]['GF_promedio'] + medias_goles[visitante]['GC_promedio']) / 2
            xg_visitante = (medias_goles[visitante]['GF_promedio'] + medias_goles[local]['GC_promedio']) / 2
            
            sim_local = np.random.poisson(xg_local, 10000)
            sim_visitante = np.random.poisson(xg_visitante, 10000)
            resultados_texto = [f"{l}-{v}" for l, v in zip(sim_local, sim_visitante)]
            marcador_mas_probable = Counter(resultados_texto).most_common(1)[0][0]
            goles_pred_local, goles_pred_visitante = marcador_mas_probable.split('-')
            
            # --- MOSTRAR RESULTADOS EN PANTALLA ---
            st.markdown("---")
            st.markdown(f"<h2 style='text-align: center;'>🏟️ {local}  {goles_pred_local} - {goles_pred_visitante}  {visitante}</h2>", unsafe_allow_html=True)
            st.markdown(f"<p style='text-align: center; color: gray;'>Marcador más probable ({enfoque})</p>", unsafe_allow_html=True)
            st.markdown("---")
            
            col_p1, col_p2, col_p3 = st.columns(3)
            with col_p1:
                st.metric("Victoria Local", f"{prob_local*100:.1f}%")
                st.progress(prob_local)
            with col_p2:
                st.metric("Empate", f"{prob_empate*100:.1f}%")
                st.progress(prob_empate)
            with col_p3:
                st.metric("Victoria Visitante", f"{prob_visitante*100:.1f}%")
                st.progress(prob_visitante)

# SECCIÓN 3: COMPARADOR DE EQUIPOS
elif opcion == "3. Comparador de Equipos":
    st.title("⚖️ Comparador Táctico de Equipos")
    st.write("Analiza y compara el estado de forma reciente (promedio de los últimos 5 partidos) de dos equipos.")
    
    col1, col2 = st.columns(2)
    with col1:
        equipo1 = st.selectbox("Selecciona el Primer Equipo:", equipos_actuales, index=equipos_actuales.index('Real Madrid') if 'Real Madrid' in equipos_actuales else 0)
    with col2:
        equipo2 = st.selectbox("Selecciona el Segundo Equipo:", equipos_actuales, index=equipos_actuales.index('Barcelona') if 'Barcelona' in equipos_actuales else 1)

    if equipo1 and equipo2:
        if equipo1 == equipo2:
            st.warning("⚠️ Por favor, selecciona dos equipos diferentes para comparar.")
        else:
            stats_eq1 = estado_equipos[equipo1]
            stats_eq2 = estado_equipos[equipo2]
            
            # Cogemos todas las columnas que empiezan por 'Home_' y les quitamos ese prefijo
            cols_stats = [c for c in df.columns if c.startswith('Home_')]
            nombres_limpios = [c.replace('Home_', '') for c in cols_stats]
            
            df_comp = pd.DataFrame({
                'Estadística_Raw': nombres_limpios,
                equipo1: stats_eq1[:len(nombres_limpios)],
                equipo2: stats_eq2[:len(nombres_limpios)]
            })
            
            # --- AÑADIMOS MÁS POSIBLES NOMBRES (CF_mean, CC_mean...) ---
            stats_clave = [
                'GF_mean', 'GC_mean',        
                'TF_mean', 'TC_mean',        
                'HC_mean', 'AC_mean', 'C_mean', 'CF_mean', 'CC_mean', 'Corners_mean', # Todas las opciones de córners
                'FF_mean', 'YC_mean',        
                'HR_mean', 'RC_mean'         
            ]
            
            df_grafico = df_comp[df_comp['Estadística_Raw'].isin(stats_clave)].copy()
            
            # Traducciones al español
            traducciones = {
                'GF_mean': 'Goles a Favor', 
                'GC_mean': 'Goles en Contra',
                'TF_mean': 'Tiros a Favor', 
                'TC_mean': 'Tiros en Contra',
                'FF_mean': 'Faltas Cometidas', 
                'YC_mean': 'Tarjetas Amarillas',
                'HC_mean': 'Córners a Favor',
                'AC_mean': 'Córners en Contra',
                'C_mean': 'Córners',
                'CF_mean': 'Córners a Favor',
                'CC_mean': 'Córners en Contra',
                'Corners_mean': 'Córners',
                'HR_mean': 'Tarjetas Rojas',
                'RC_mean': 'Tarjetas Rojas'     
            }
            df_grafico['Estadística'] = df_grafico['Estadística_Raw'].map(lambda x: traducciones.get(x, x))
            df_grafico = df_grafico.drop_duplicates(subset=['Estadística'])
            
            st.markdown("---")
            st.markdown(f"### 📊 Cara a Cara: {equipo1} vs {equipo2}")
            
            fig, ax = plt.subplots(figsize=(14, 6))
            x = np.arange(len(df_grafico['Estadística']))
            width = 0.35  
            
            bar1 = ax.bar(x - width/2, df_grafico[equipo1], width, label=equipo1, color='#1f77b4')
            bar2 = ax.bar(x + width/2, df_grafico[equipo2], width, label=equipo2, color='#ff7f0e')
            
            ax.set_ylabel('Promedio por Partido', fontsize=12)
            ax.set_title('Rendimiento Promedio (Últimos 5 partidos)', pad=20, fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(df_grafico['Estadística'], rotation=45, ha='right', fontsize=11)
            ax.legend(fontsize=12)
            
            ax.bar_label(bar1, fmt='%.1f', padding=3, fontsize=10)
            ax.bar_label(bar2, fmt='%.1f', padding=3, fontsize=10)
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            plt.tight_layout() 
            st.pyplot(fig)
            
            # --- CHIVATO DE VARIABLES (SOLO PARA NOSOTROS) ---
            with st.expander("🔍 MODO DESARROLLADOR: Ver nombres reales de las variables"):
                st.write("Estos son los nombres exactos que tienen las columnas de tu modelo:")
                st.write(nombres_limpios)

# SECCIÓN 4: EXPLICABILIDAD
elif opcion == "4. Explicabilidad del Modelo":
    st.title("🧠 ¿Cómo piensa la Inteligencia Artificial?")
    st.write("Utilizamos técnicas avanzadas para entender qué factores determinan el resultado de un partido.")
    
    # Creamos dos pestañas
    tab1, tab2 = st.tabs(["📊 Importancia Global", "🔬 Análisis Detallado (SHAP)"])
    
    with tab1:
        st.subheader("Importancia de las Variables")
        st.write("Este gráfico muestra qué estadísticas tienen más peso en el modelo sumando local y visitante.")
        # Ajusta el nombre del archivo según lo tengas (.jpg o .png)
        st.image("importancia_variables_lr.png", use_container_width=True)
        
    with tab2:
        st.subheader("Análisis SHAP (IA Explicable)")
        st.write("Este gráfico muestra cómo influye cada valor. Los puntos rojos a la derecha indican que un valor alto aumenta la probabilidad de victoria.")
        try:
            st.image("shap_summary_lr.png", use_container_width=True)
        except:
            st.info("Sube el archivo 'shap_summary.png' para ver este análisis avanzado.")
# SECCIÓN 5: SIMULACIÓN DE TEMPORADA
elif opcion == "5. Simulación de Temporada":
    st.title("🏆 Simulador de Temporada Completa")
    st.write("Genera una clasificación robusta promediando 100 simulaciones de Monte Carlo.")

    import itertools
    import copy

    # --- MENÚ DE OPCIONES ---
    modo_simulacion = st.radio(
        "Selecciona el modo de simulación:",
        ["A) Continuar temporada actual (Híbrido)",
         "B) Simular temporada desde cero (Histórico)"]
    )
    
    enfoque_ia = "ADN Histórico"
    if "A)" in modo_simulacion:
        enfoque_ia = st.selectbox("Simular partidos restantes usando:", ["Estado de forma actual", "ADN Histórico"])

    if st.button("⚽ Iniciar Súper Simulación (100 Ligas)", type="primary", use_container_width=True):
        with st.spinner("Simulando 38.000 partidos..."):

            # 1. PREPARACIÓN
            df_limpio = pd.read_csv('laliga_limpio_20_26.csv').replace('Ath Madrid', 'At Madrid')          
            temporada_actual = df_limpio['Season'].max()
            equipos_20 = df_limpio[df_limpio['Season'] == temporada_actual]['HomeTeam'].unique()[:20]

            stats_base = {eq: {'Pts': 0, 'GF': 0, 'GC': 0} for eq in equipos_20}
            calendario_completo = list(itertools.permutations(equipos_20, 2))

            if "A)" in modo_simulacion:
                df_act = df_limpio[df_limpio['Season'] == temporada_actual]
                for _, row in df_act.iterrows():
                    local, visitante = row['HomeTeam'], row['AwayTeam']
                    if local in stats_base and visitante in stats_base:
                        stats_base[local]['GF'] += row['FTHG']
                        stats_base[local]['GC'] += row['FTAG']
                        stats_base[visitante]['GF'] += row['FTAG']
                        stats_base[visitante]['GC'] += row['FTHG']
                        if row['FTR'] == 'H': stats_base[local]['Pts'] += 3
                        elif row['FTR'] == 'D': 
                            stats_base[local]['Pts'] += 1
                            stats_base[visitante]['Pts'] += 1
                        elif row['FTR'] == 'A': stats_base[visitante]['Pts'] += 3
                
                partidos_restantes = [p for p in calendario_completo if p not in zip(df_act['HomeTeam'], df_act['AwayTeam'])]
            else:
                partidos_restantes = calendario_completo

            # 2. MOTOR MONTE CARLO (100 ITERACIONES)
            n_simulaciones = 100
            historial = {eq: {'Pts': [], 'GF': [], 'GC': []} for eq in equipos_20}
            pb = st.progress(0)

            for i in range(n_simulaciones):
                stats_it = copy.deepcopy(stats_base)
                
                for local, visitante in partidos_restantes:
                    if local not in adn_equipos or visitante not in adn_equipos: continue
                    
                    # Selección de datos
                    if enfoque_ia == "ADN Histórico" or "B)" in modo_simulacion:
                        st_l, st_v = adn_equipos[local]['Local'], adn_equipos[visitante]['Visitante']
                    else:
                        st_l, st_v = estado_equipos[local], estado_equipos[visitante]
                    
                    # Predicción 1X2 con Prestigio y Temperatura
                    fila_df = pd.DataFrame([np.concatenate([st_l, st_v])], columns=modelo.feature_names_in_)
                    probs = modelo.predict_proba(fila_df)[0].copy()
                    
            
                    
                    # Temperatura suave para potenciar ligeramente a los favoritos (sin romper el realismo)
                    probs = (probs ** (1/0.85)) / ((probs ** (1/0.85)).sum())
                    res = np.random.choice([0, 1, 2], p=probs)

                    # Goles (Poisson Real)
                    xg_l = (medias_goles[local]['GF_promedio'] + medias_goles[visitante]['GC_promedio']) / 2
                    xg_v = (medias_goles[visitante]['GF_promedio'] + medias_goles[local]['GC_promedio']) / 2
                    g_l, g_v = np.random.poisson(xg_l), np.random.poisson(xg_v)

                    if res == 0 and g_l <= g_v: g_l = g_v + 1
                    elif res == 1: g_l = g_v = max(g_l, g_v)
                    elif res == 2 and g_v <= g_l: g_v = g_l + 1

                    stats_it[local]['GF'] += g_l; stats_it[local]['GC'] += g_v
                    stats_it[visitante]['GF'] += g_v; stats_it[visitante]['GC'] += g_l

                    if res == 0: stats_it[local]['Pts'] += 3
                    elif res == 1: stats_it[local]['Pts'] += 1; stats_it[visitante]['Pts'] += 1
                    else: stats_it[visitante]['Pts'] += 3
                
                for eq in equipos_20:
                    historial[eq]['Pts'].append(stats_it[eq]['Pts'])
                    historial[eq]['GF'].append(stats_it[eq]['GF'])
                    historial[eq]['GC'].append(stats_it[eq]['GC'])
                pb.progress((i + 1) / n_simulaciones)

            pb.empty()

            # 3. CONSTRUIR TABLA FINAL
            res_fin = []
            for eq, datos in historial.items():
                res_fin.append({
                    'Equipo': eq,
                    'Pts': int(np.mean(datos['Pts'])),
                    'GF': int(np.mean(datos['GF'])),
                    'GC': int(np.mean(datos['GC'])),
                    'DG': int(np.mean(datos['GF'])) - int(np.mean(datos['GC']))
                })

            df_final = pd.DataFrame(res_fin).sort_values(by=['Pts', 'DG', 'GF'], ascending=False)
            df_final.insert(0, 'Pos', range(1, len(df_final) + 1))
            df_final = pd.DataFrame(res_fin)
            
            # Ordenar como en la vida real: Puntos > Diferencia Goles > Goles a Favor
            df_final = df_final.sort_values(by=['Pts', 'DG', 'GF'], ascending=[False, False, False])
            df_final.insert(0, 'Pos', range(1, len(df_final) + 1))
     
            st.markdown("---")
            st.markdown("### 🏆 Clasificación Final Proyectada")

            def color_filas(row):
                if row['Pos'] == 1: return ['background-color: rgba(255, 215, 0, 0.3); color: white'] * len(row)
                elif row['Pos'] <= 4: return ['background-color: rgba(31, 119, 180, 0.3); color: white'] * len(row)
                elif row['Pos'] == 5: return ['background-color: rgba(255, 127, 14, 0.3); color: white'] * len(row)
                elif row['Pos'] == 6: return ['background-color: rgba(44, 160, 44, 0.3); color: white'] * len(row)
                elif row['Pos'] >= 18: return ['background-color: rgba(214, 39, 40, 0.3); color: white'] * len(row)
                return [''] * len(row)
            
            # Mostrar la tabla sin el índice de pandas (hide_index=True)
            st.dataframe(df_final.style.apply(color_filas, axis=1), use_container_width=True, height=750, hide_index=True)
            st.caption("🟡 Campeón | 🔵 Champions League | 🟠 Europa League | 🟢 Conference League | 🔴 Descenso")

# SECCIÓN 6: CHATBOT IA (Versión con Memoria de Temporadas)
elif opcion == "6. Chatbot IA":
    st.title("🤖 Analista de Datos Inteligente")
    st.write("Consulta goles, tarjetas y resultados de cualquier temporada (2020-2026).")

    import google.generativeai as genai
    import re
    import os
    import google.generativeai as genai
    import re

    # 1. Configuración
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        st.error("No se encontró la clave de Gemini. Por favor, configúrala en tu archivo .env local.")
        st.stop() # Esto detiene la ejecución de esta pestaña sin romper el resto de la app
        
    genai.configure(api_key=api_key) 
    model = genai.GenerativeModel("models/gemini-flash-latest")


    df_chat = pd.read_csv('laliga_limpio_20_26.csv').replace('Ath Madrid', 'At Madrid')
    lista_equipos = sorted(df_chat["HomeTeam"].unique())
    
    pregunta = st.text_input("Haz tu pregunta:", placeholder="Ej: ¿Cuántas tarjetas amarillas tuvo el Getafe en la 22-23?")

    if pregunta:
        with st.spinner("Buscando en los archivos históricos..."):
            
            # --- PASO A: DETECTOR DE TEMPORADA ---
            # Buscamos patrones como "22-23", "23-24", etc.
            temp_encontrada = re.findall(r'\d{2}-\d{2}', pregunta)
            
            if temp_encontrada:
                temp_busqueda = temp_encontrada[0]
                # Filtramos el Excel solo por esa temporada
                df_filtrado = df_chat[df_chat['Season'] == temp_busqueda]
                contexto_texto = f"DATOS DE LA TEMPORADA {temp_busqueda}:\n" + df_filtrado.to_string(index=False)
            else:
                # Si no menciona temporada, mandamos lo más reciente (25-26)
                df_filtrado = df_chat.tail(20)
                contexto_texto = "DATOS MÁS RECIENTES (TEMPORADA 25-26):\n" + df_filtrado.to_string(index=False)

            # --- PASO B: RE-FILTRADO POR EQUIPO (Para no saturar la API) ---
            equipos_en_pregunta = [eq for eq in lista_equipos if eq.lower() in pregunta.lower()]
            if equipos_en_pregunta:
                # Si menciona equipos, nos aseguramos de que esos datos estén en el texto
                eq = equipos_en_pregunta[0]
                # Cogemos una muestra representativa de ese equipo en esa temporada
                contexto_texto = df_filtrado[(df_filtrado['HomeTeam'] == eq) | (df_filtrado['AwayTeam'] == eq)].to_string(index=False)

            # --- PASO C: PROMPT ---
            prompt = f"""
            Eres un analista experto en datos deportivos de LaLiga. 
            USA ESTOS DATOS REALES EXTRAÍDOS DE LA BASE DE DATOS:
            {contexto_texto}
            
            PREGUNTA DEL USUARIO: {pregunta}
            
            REGLAS DE ORO: 
            1. Responde de forma conversacional, directa y natural.
            2. NUNCA menciones conceptos técnicos como "filas", "índices", "dataframe", "la tabla que me has pasado" ni números de registro irrelevantes.
            3. Haz los cálculos matemáticos necesarios (sumar tarjetas, contar victorias) antes de dar la respuesta final al usuario.
            4. Si te preguntan por una temporada, cíñete estrictamente a los datos que te he proporcionado arriba.
            """

            try:
                response = model.generate_content(prompt)
                st.subheader("📊 Respuesta:")
                st.markdown(response.text)
            except Exception as e:
                # --- DETECCIÓN DE LÍMITE DE CUOTA (ERROR 429) ---
                if "429" in str(e) or "quota" in str(e).lower():
                    st.error("⏳ **Límite de consultas alcanzado**")
                    st.warning("""
                        Has agotado las peticiones gratuitas diarias de la IA (Límite: 20/día). 
                        
                        **¿Qué puedes hacer?**
                        1. Espera unos segundos y vuelve a intentarlo (si es un error de velocidad).
                        2. Si es el límite diario, tendrás que esperar a mañana o usar una API Key diferente.
                        3. Usa el **'Explorador de Datos'** en el menú lateral para consultar estadísticas manualmente sin depender de la IA.
                    """)
                    
                    # Modo de emergencia: Intentamos dar una respuesta básica con Python
                    equipos_en_pregunta = [eq for eq in lista_equipos if eq.lower() in pregunta.lower()]
                    if equipos_en_pregunta:
                        st.info(f"💡 Mientras tanto, puedo decirte que tengo {len(df_chat[df_chat['HomeTeam']==equipos_en_pregunta[0]])} partidos registrados del {equipos_en_pregunta[0]}.")
                
                else:
                    # Otros errores (conexión, etc.)
                    st.error(f"Se ha producido un error inesperado: {e}")