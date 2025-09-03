import pandas as pd
import joblib
import os
import numpy as np

# Sistema de pontuação F1 2025 (top 10 pontuam)
POINTS_SYSTEM = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}

def simulate_f1_2025_prediction():
    print("=== SIMULAÇÃO DE PREVISÃO F1 2025 ===\n")
    
    # Verificar se os modelos existem
    model_dir = 'archive/models'
    if not os.path.exists(model_dir):
        print("Modelos não encontrados. Execute primeiro o main_f1_mlp.py para treinar o modelo.")
        print("Executando treinamento...")
        
        # Executar o script de treinamento
        import subprocess
        try:
            subprocess.run(['python', 'archive/main_f1_mlp.py'], check=True, cwd='.')
        except:
            print("Erro ao executar treinamento. Continuando com simulação...")
            simulate_championship_without_model()
            return
    
    try:
        # Carregar modelos
        mlp = joblib.load(os.path.join(model_dir, 'f1_mlp_sklearn.joblib'))
        scaler = joblib.load(os.path.join(model_dir, 'scaler.joblib'))
        le_driver = joblib.load(os.path.join(model_dir, 'le_driver.joblib'))
        le_constructor = joblib.load(os.path.join(model_dir, 'le_constructor.joblib'))
        
        print("Modelos carregados com sucesso!")
        
        # Carregar dados históricos para simular 2025
        df_historical = pd.read_csv('archive/F1 Races 2020-2024.csv')
        df_2024 = df_historical[df_historical['year'] == 2024]
        
        if df_2024.empty:
            latest_year = df_historical['year'].max()
            df_2024 = df_historical[df_historical['year'] == latest_year]
            print(f"Usando dados do ano {latest_year} como base")
        
        # Simular dados de 2025
        unique_drivers = df_2024['driverId'].unique()[:20]  # Top 20 pilotos
        num_races = 23
        
        simulated_data = []
        for race_id in range(1, num_races + 1):
            for i, driver in enumerate(unique_drivers):
                driver_data = df_2024[df_2024['driverId'] == driver].iloc[0]
                
                simulated_row = {
                    'raceId': race_id,
                    'year': 2025,
                    'driverId': driver,
                    'constructorId': driver_data['constructorId'],
                    'grid': np.random.randint(1, 21),
                    'rainy': np.random.choice([0, 1], p=[0.9, 0.1]),
                    'Turns': driver_data.get('Turns', 14),
                    'Length': driver_data.get('Length', 5.5),
                    'Driver Top 3 Finish Percentage (Last Year)': driver_data.get('Driver Top 3 Finish Percentage (Last Year)', 0.2),
                    'Constructor Top 3 Finish Percentage (Last Year)': driver_data.get('Constructor Top 3 Finish Percentage (Last Year)', 0.2),
                    'Driver Top 3 Finish Percentage (This Year till last race)': driver_data.get('Driver Top 3 Finish Percentage (This Year till last race)', 0.15),
                    'Constructor Top 3 Finish Percentage (This Year till last race)': driver_data.get('Constructor Top 3 Finish Percentage (This Year till last race)', 0.15),
                    'Driver Avg position (Last Year)': driver_data.get('Driver Avg position (Last Year)', 10.5),
                    'Constructor Avg position (Last Year)': driver_data.get('Constructor Avg position (Last Year)', 10.5),
                    'Driver Average Position (This Year till last race)': driver_data.get('Driver Average Position (This Year till last race)', 10.5),
                    'Constructor Average Position (This Year till last race)': driver_data.get('Constructor Average Position (This Year till last race)', 10.5),
                    'position_previous_race': np.random.randint(1, 21),
                    'nro_cond_escuderia': driver_data.get('nro_cond_escuderia', 2),
                    'prom_points_10': driver_data.get('prom_points_10', 5),
                    'wins': driver_data.get('wins', 0),
                    'wins_cons': driver_data.get('wins_cons', 0),
                }
                simulated_data.append(simulated_row)
        
        df_2025 = pd.DataFrame(simulated_data)
        
        # Preparar features
        features = [
            'grid', 'rainy', 'Turns', 'Length',
            'Driver Top 3 Finish Percentage (Last Year)',
            'Constructor Top 3 Finish Percentage (Last Year)',
            'Driver Top 3 Finish Percentage (This Year till last race)',
            'Constructor Top 3 Finish Percentage (This Year till last race)',
            'Driver Avg position (Last Year)',
            'Constructor Avg position (Last Year)',
            'Driver Average Position (This Year till last race)',
            'Constructor Average Position (This Year till last race)',
            'position_previous_race', 'nro_cond_escuderia',
            'prom_points_10', 'wins', 'wins_cons'
        ]
        features = [f for f in features if f in df_2025.columns]
        
        # Aplicar encoders
        df_2025['driver_enc'] = le_driver.transform(df_2025['driverId'])
        df_2025['constructor_enc'] = le_constructor.transform(df_2025['constructorId'])
        
        # Preparar X
        X_2025 = df_2025[features + ['driver_enc', 'constructor_enc']].fillna(0)
        X_2025_scaled = scaler.transform(X_2025)
        
        # Prever probabilidades
        probs = mlp.predict_proba(X_2025_scaled)[:, 1]
        df_2025['prob_win'] = probs
        
        # Calcular pontos esperados
        def calculate_expected_points(prob_win):
            expected_points = prob_win * POINTS_SYSTEM[1]  # Pontos por vitória
            
            # Estimar pontos de outras posições
            remaining_prob = 1 - prob_win
            position_weights = np.array([0.3, 0.25, 0.2, 0.15, 0.1, 0.08, 0.06, 0.04, 0.02])
            position_weights = position_weights * (prob_win + 0.1)
            position_weights = position_weights / position_weights.sum() * remaining_prob * 0.6
            
            for i, weight in enumerate(position_weights):
                position = i + 2
                if position <= 10:
                    expected_points += weight * POINTS_SYSTEM[position]
            
            return expected_points
        
        df_2025['expected_points'] = df_2025['prob_win'].apply(calculate_expected_points)
        
        # Calcular campeonato
        championship = df_2025.groupby('driverId').agg({
            'expected_points': 'sum',
            'prob_win': ['mean', 'sum']
        }).round(2)
        
        championship.columns = ['Pontos_Esperados', 'Prob_Vitoria_Media', 'Vitorias_Esperadas']
        championship = championship.sort_values('Pontos_Esperados', ascending=False)
        
        print("TOP 10 CANDIDATOS AO TÍTULO F1 2025:")
        print("="*50)
        for i, (driver, data) in enumerate(championship.head(10).iterrows(), 1):
            print(f"{i:2d}º {driver:15s} - {data['Pontos_Esperados']:6.1f} pts | {data['Vitorias_Esperadas']:4.1f} vitórias")
        
        print(f"\n🏆 CAMPEÃO PREVISTO: {championship.index[0]}")
        print(f"   Pontos esperados: {championship.iloc[0]['Pontos_Esperados']:.1f}")
        print(f"   Vitórias esperadas: {championship.iloc[0]['Vitorias_Esperadas']:.1f}")
        
        # Top 3 em algumas corridas
        print("\n=== AMOSTRA DE FAVORITOS POR CORRIDA ===")
        for race_id in [1, 5, 10, 15, 20]:
            race_data = df_2025[df_2025['raceId'] == race_id].nlargest(3, 'prob_win')
            print(f"\nCorrida {race_id}:")
            for i, (_, row) in enumerate(race_data.iterrows(), 1):
                print(f"  {i}º {row['driverId']:15s} - {row['prob_win']:.3f}")
                
    except Exception as e:
        print(f"Erro ao carregar modelos: {e}")
        simulate_championship_without_model()

def simulate_championship_without_model():
    """Simulação simples sem modelo treinado"""
    print("\n=== SIMULAÇÃO SIMPLIFICADA (SEM MODELO TREINADO) ===")
    
    # Lista de pilotos fictícios baseados em 2024
    drivers = [
        'verstappen', 'hamilton', 'leclerc', 'norris', 'piastri',
        'sainz', 'russell', 'perez', 'alonso', 'stroll',
        'gasly', 'ocon', 'albon', 'sargeant', 'bottas',
        'zhou', 'magnussen', 'hulkenberg', 'tsunoda', 'ricciardo'
    ]
    
    # Simular probabilidades baseadas em performance histórica
    driver_skills = {
        'verstappen': 0.35, 'hamilton': 0.25, 'leclerc': 0.20,
        'norris': 0.15, 'piastri': 0.12, 'sainz': 0.12,
        'russell': 0.10, 'perez': 0.08, 'alonso': 0.08,
        'stroll': 0.03, 'gasly': 0.05, 'ocon': 0.04,
        'albon': 0.02, 'sargeant': 0.01, 'bottas': 0.03,
        'zhou': 0.01, 'magnussen': 0.02, 'hulkenberg': 0.02,
        'tsunoda': 0.02, 'ricciardo': 0.03
    }
    
    total_points = {}
    total_wins = {}
    
    for driver in drivers:
        skill = driver_skills.get(driver, 0.05)
        # 23 corridas simuladas
        expected_points_per_race = skill * 25 + (1-skill) * 8  # Média ponderada
        total_points[driver] = expected_points_per_race * 23
        total_wins[driver] = skill * 23
    
    # Ordenar por pontos
    sorted_drivers = sorted(total_points.items(), key=lambda x: x[1], reverse=True)
    
    print("PREVISÃO CAMPEONATO F1 2025 (Simulação):")
    print("="*50)
    for i, (driver, points) in enumerate(sorted_drivers[:10], 1):
        wins = total_wins[driver]
        print(f"{i:2d}º {driver.capitalize():15s} - {points:6.1f} pts | {wins:4.1f} vitórias")
    
    winner = sorted_drivers[0][0]
    print(f"\n🏆 CAMPEÃO PREVISTO: {winner.upper()}")

if __name__ == '__main__':
    simulate_f1_2025_prediction()
