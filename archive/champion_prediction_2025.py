#!/usr/bin/env python3
# champion_prediction_2025.py
# Previsão do Campeão F1 2025 baseado nos dados históricos 2009-2024

import os
import numpy as np
import pandas as pd
import joblib
from main_f1_mlp import build_and_train

# Sistema de pontuação F1
POINTS_SYSTEM = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}

def get_latest_driver_constructor_mapping():
    """Pega o mapeamento mais recente de piloto->construtor dos dados 2024"""
    races = pd.read_csv('races.csv')
    results = pd.read_csv('results.csv')
    
    # Dados de 2024
    races_2024 = races[races['year'] == 2024]
    results_2024 = results.merge(races_2024[['raceId', 'year']], on='raceId')
    
    # Pega a equipe mais frequente de cada piloto em 2024
    driver_constructor = results_2024.groupby('driverId')['constructorId'].agg(
        lambda x: x.value_counts().index[0]
    ).to_dict()
    
    return driver_constructor, results_2024['driverId'].unique()

def calculate_expected_points(prob_win, base_skill=0.1):
    """
    Calcula pontos esperados baseado na probabilidade de vitória
    """
    # Pontos por vitória
    expected = prob_win * POINTS_SYSTEM[1]
    
    # Distribui probabilidade para outras posições
    remaining_prob = 1 - prob_win
    
    # Pesos para posições 2-10 (baseado na competitividade do piloto)
    position_weights = np.array([0.35, 0.25, 0.18, 0.12, 0.08, 0.06, 0.04, 0.03, 0.02])
    
    # Ajusta baseado na habilidade do piloto
    skill_multiplier = max(prob_win + base_skill, 0.05)
    position_weights = position_weights * skill_multiplier
    
    # Normaliza para usar toda a probabilidade restante
    position_weights = position_weights / position_weights.sum() * remaining_prob * 0.7  # 70% chance de pontuar
    
    for i, weight in enumerate(position_weights):
        position = i + 2  # Posições 2-10
        if position <= 10:
            expected += weight * POINTS_SYSTEM[position]
    
    return expected

def get_driver_historical_stats():
    """Calcula estatísticas históricas dos pilotos para melhor estimativa"""
    races = pd.read_csv('races.csv')
    results = pd.read_csv('results.csv')
    
    # Merge dados
    df = results.merge(races[['raceId', 'year']], on='raceId')
    
    # Apenas anos recentes (2020-2024) para relevância
    df_recent = df[df['year'] >= 2020].copy()
    
    # Calcular estatísticas por piloto
    driver_stats = df_recent.groupby('driverId').agg({
        'positionOrder': ['mean', 'count'],
        'points': 'mean'
    }).round(3)
    
    driver_stats.columns = ['avg_position', 'races_count', 'avg_points']
    
    # Calcular taxa de vitórias e pódios
    wins = df_recent[df_recent['positionOrder'] == 1].groupby('driverId').size()
    podiums = df_recent[df_recent['positionOrder'] <= 3].groupby('driverId').size()
    
    driver_stats['wins'] = wins.fillna(0)
    driver_stats['podiums'] = podiums.fillna(0)
    driver_stats['win_rate'] = (driver_stats['wins'] / driver_stats['races_count']).fillna(0)
    driver_stats['podium_rate'] = (driver_stats['podiums'] / driver_stats['races_count']).fillna(0)
    
    return driver_stats

def predict_f1_champion_2025():
    """Função principal para prever o campeão F1 2025"""
    
    print("🏁 PREVISÃO CAMPEÃO FÓRMULA 1 2025 🏁")
    print("=" * 50)
    
    # Verificar se o modelo existe, senão treinar
    models_dir = 'models'
    model_path = os.path.join(models_dir, 'f1_mlp_sklearn.joblib')
    
    if not os.path.exists(model_path):
        print("Modelo não encontrado. Treinando novo modelo...")
        print("Isso pode levar alguns minutos...")
        
        current_dir = os.getcwd()
        mlp, scaler, (le_driver, le_constructor), features = build_and_train(
            data_dir=current_dir, 
            out_dir=models_dir, 
            test_year=2024
        )
        print("\nModelo treinado com sucesso!")
    else:
        print("Carregando modelo existente...")
        # Carregar modelos
        mlp = joblib.load(model_path)
        scaler = joblib.load(os.path.join(models_dir, 'scaler.joblib'))
        le_driver = joblib.load(os.path.join(models_dir, 'le_driver.joblib'))
        le_constructor = joblib.load(os.path.join(models_dir, 'le_constructor.joblib'))
        
        # Carregar features usadas
        features_file = os.path.join(models_dir, 'features_used.csv')
        if os.path.exists(features_file):
            with open(features_file, 'r') as f:
                features = [line.strip() for line in f if line.strip()]
        else:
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
                'prom_points_10', 'wins', 'wins_cons',
                'driver_enc', 'constructor_enc'
            ]
    
    # Obter pilotos e equipes de 2024
    driver_constructor_map, active_drivers = get_latest_driver_constructor_mapping()
    driver_stats = get_driver_historical_stats()
    
    print(f"\nSimulando temporada 2025 com {len(active_drivers)} pilotos ativos...")
    
    # Simular temporada 2025 (23 corridas)
    num_races = 23
    np.random.seed(42)  # Para resultados consistentes
    
    simulated_data = []
    
    for race_id in range(1, num_races + 1):
        for driver_id in active_drivers:
            constructor_id = driver_constructor_map.get(driver_id, 1)
            
            # Estatísticas históricas do piloto
            if driver_id in driver_stats.index:
                stats = driver_stats.loc[driver_id]
                base_skill = min(stats['win_rate'] * 2 + stats['podium_rate'] * 0.5, 0.8)
                avg_grid = max(1, min(20, stats['avg_position'] + np.random.normal(0, 2)))
            else:
                base_skill = 0.05  # Piloto novo/reserva
                avg_grid = np.random.randint(15, 21)  # Grid mais atrás para novatos
            
            # Simular condições da corrida
            grid_pos = max(1, min(20, int(avg_grid + np.random.normal(0, 3))))
            rainy = np.random.choice([0, 1], p=[0.85, 0.15])  # 15% chance de chuva
            
            # Features baseadas em estatísticas históricas e simulação
            simulated_row = {
                'raceId': race_id,
                'year': 2025,
                'driverId': driver_id,
                'constructorId': constructor_id,
                'grid': grid_pos,
                'rainy': rainy,
                'Turns': np.random.uniform(12, 18),  # Número de curvas
                'Length': np.random.uniform(4.5, 7.0),  # Comprimento da pista
                
                # Estatísticas baseadas no histórico do piloto
                'Driver Top 3 Finish Percentage (Last Year)': stats.get('podium_rate', 0.1) if driver_id in driver_stats.index else 0.05,
                'Constructor Top 3 Finish Percentage (Last Year)': 0.25,  # Média estimada
                'Driver Top 3 Finish Percentage (This Year till last race)': stats.get('podium_rate', 0.1) * 0.8 if driver_id in driver_stats.index else 0.03,
                'Constructor Top 3 Finish Percentage (This Year till last race)': 0.20,
                
                'Driver Avg position (Last Year)': stats.get('avg_position', 12) if driver_id in driver_stats.index else 15,
                'Constructor Avg position (Last Year)': 10.0,
                'Driver Average Position (This Year till last race)': stats.get('avg_position', 12) if driver_id in driver_stats.index else 15,
                'Constructor Average Position (This Year till last race)': 10.0,
                
                'position_previous_race': np.random.randint(1, 21),
                'nro_cond_escuderia': 2,  # Normalmente 2 pilotos por equipe
                'prom_points_10': stats.get('avg_points', 2) if driver_id in driver_stats.index else 1,
                'wins': 0,  # Wins no ano atual (início da temporada)
                'wins_cons': 0,  # Wins da equipe no ano atual
            }
            simulated_data.append(simulated_row)
    
    df_2025 = pd.DataFrame(simulated_data)
    
    # Aplicar encoders
    try:
        df_2025['driver_enc'] = le_driver.transform(df_2025['driverId'])
    except ValueError:
        # Para pilotos novos, usar encoding especial
        known_drivers = set(le_driver.classes_)
        max_encoding = len(le_driver.classes_)
        
        driver_encoding = {}
        for driver in df_2025['driverId'].unique():
            if driver in known_drivers:
                driver_encoding[driver] = le_driver.transform([driver])[0]
            else:
                driver_encoding[driver] = max_encoding
                max_encoding += 1
        
        df_2025['driver_enc'] = df_2025['driverId'].map(driver_encoding)
    
    try:
        df_2025['constructor_enc'] = le_constructor.transform(df_2025['constructorId'])
    except ValueError:
        # Mesmo processo para construtores
        known_constructors = set(le_constructor.classes_)
        max_encoding = len(le_constructor.classes_)
        
        constructor_encoding = {}
        for constructor in df_2025['constructorId'].unique():
            if constructor in known_constructors:
                constructor_encoding[constructor] = le_constructor.transform([constructor])[0]
            else:
                constructor_encoding[constructor] = max_encoding
                max_encoding += 1
        
        df_2025['constructor_enc'] = df_2025['constructorId'].map(constructor_encoding)
    
    # Preparar features para predição
    X_2025 = df_2025[features].fillna(0)
    X_2025_scaled = scaler.transform(X_2025)
    
    # Fazer predições
    probabilities = mlp.predict_proba(X_2025_scaled)[:, 1]
    df_2025['prob_win'] = probabilities
    
    # Calcular pontos esperados
    df_2025['expected_points'] = df_2025.apply(
        lambda row: calculate_expected_points(
            row['prob_win'], 
            driver_stats.loc[row['driverId'], 'win_rate'] if row['driverId'] in driver_stats.index else 0.05
        ), axis=1
    )
    
    # Calcular pontuação total do campeonato
    championship_standings = df_2025.groupby('driverId').agg({
        'expected_points': 'sum',
        'prob_win': ['mean', 'sum']
    }).round(2)
    
    championship_standings.columns = ['Pontos_Esperados', 'Prob_Vitoria_Media', 'Vitorias_Esperadas']
    championship_standings = championship_standings.sort_values('Pontos_Esperados', ascending=False)
    
    # Carregar nomes dos pilotos para exibição
    drivers_df = pd.read_csv('drivers.csv')
    driver_names = drivers_df.set_index('driverId')[['forename', 'surname', 'code']].to_dict('index')
    
    print("\n" + "="*60)
    print("🏆 TOP 15 CANDIDATOS AO TÍTULO F1 2025 🏆")
    print("="*60)
    
    for i, (driver_id, data) in enumerate(championship_standings.head(15).iterrows(), 1):
        if driver_id in driver_names:
            name = f"{driver_names[driver_id]['forename']} {driver_names[driver_id]['surname']}"
            code = driver_names[driver_id].get('code', '???')
        else:
            name = f"Driver {driver_id}"
            code = "???"
        
        print(f"{i:2d}º {code:3s} {name:25s} | {data['Pontos_Esperados']:6.1f} pts | {data['Vitorias_Esperadas']:4.1f} vitórias")
    
    # Campeão previsto
    champion_id = championship_standings.index[0]
    champion_data = championship_standings.iloc[0]
    
    if champion_id in driver_names:
        champion_name = f"{driver_names[champion_id]['forename']} {driver_names[champion_id]['surname']}"
        champion_code = driver_names[champion_id].get('code', '???')
    else:
        champion_name = f"Driver {champion_id}"
        champion_code = "???"
    
    print("\n" + "🏆" * 20)
    print(f"CAMPEÃO PREVISTO F1 2025: {champion_code} - {champion_name}")
    print(f"Pontos esperados: {champion_data['Pontos_Esperados']:.1f}")
    print(f"Vitórias esperadas: {champion_data['Vitorias_Esperadas']:.1f}")
    print(f"Probabilidade média de vitória por corrida: {champion_data['Prob_Vitoria_Media']:.3f}")
    print("🏆" * 20)
    
    # Análise adicional: Top 3 por algumas corridas exemplo
    print(f"\n📊 AMOSTRA DE FAVORITOS POR CORRIDA:")
    print("-" * 50)
    
    sample_races = [1, 5, 10, 15, 20]
    for race_id in sample_races:
        race_data = df_2025[df_2025['raceId'] == race_id].nlargest(3, 'prob_win')
        race_name = ["Bahrein", "Miami", "Reino Unido", "Singapura", "Brasil"][sample_races.index(race_id)]
        
        print(f"\nCorrida {race_id} ({race_name}):")
        for i, (_, row) in enumerate(race_data.iterrows(), 1):
            driver_id = row['driverId']
            if driver_id in driver_names:
                code = driver_names[driver_id].get('code', '???')
            else:
                code = "???"
            print(f"  {i}º {code:3s} - {row['prob_win']:.3f} ({row['expected_points']:.1f} pts)")
    
    print(f"\n📈 ESTATÍSTICAS DA SIMULAÇÃO:")
    print(f"• Corridas simuladas: {num_races}")
    print(f"• Pilotos ativos: {len(active_drivers)}")
    print(f"• Total de predições: {len(df_2025)}")
    print(f"• Modelo baseado em dados: 2009-2024")
    
    return championship_standings, df_2025

if __name__ == '__main__':
    try:
        championship, race_data = predict_f1_champion_2025()
        
        # Opção de salvar resultados
        save_results = input("\nDeseja salvar os resultados em CSV? (s/n): ").lower().strip()
        if save_results in ['s', 'sim', 'y', 'yes']:
            championship.to_csv('championship_prediction_2025.csv')
            race_data.to_csv('race_predictions_2025.csv', index=False)
            print("Resultados salvos em 'championship_prediction_2025.csv' e 'race_predictions_2025.csv'")
        
    except Exception as e:
        print(f"Erro durante a execução: {e}")
        import traceback
        traceback.print_exc()
