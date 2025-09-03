#!/usr/bin/env python3
# f1_2025_simple_prediction.py
# Previsão simples do campeão F1 2025

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def predict_f1_champion():
    print("🏁 PREVISÃO CAMPEÃO F1 2025 🏁")
    print("=" * 50)
    
    try:
        # Carregar dados
        print("Carregando dados...")
        races = pd.read_csv('races.csv')
        results = pd.read_csv('results.csv')
        drivers = pd.read_csv('drivers.csv')
        
        # Merge dados
        df = results.merge(races[['raceId', 'year', 'round']], on='raceId')
        
        # Preparar dados para análise
        df['is_winner'] = (df['positionOrder'] == 1).astype(int)
        df['points'] = df['points'].fillna(0)
        df['grid'] = df['grid'].fillna(20)
        
        # Filtrar anos recentes (2018-2024) para relevância
        df_recent = df[df['year'] >= 2018].copy()
        
        print(f"Dados carregados: {len(df_recent)} registros de {df_recent['year'].min()}-{df_recent['year'].max()}")
        
        # Calcular estatísticas por piloto
        driver_stats = df_recent.groupby('driverId').agg({
            'positionOrder': ['mean', 'count'],
            'points': ['sum', 'mean'],
            'grid': 'mean',
            'is_winner': 'sum'
        }).round(3)
        
        driver_stats.columns = ['avg_position', 'races', 'total_points', 'avg_points', 'avg_grid', 'wins']
        
        # Filtrar pilotos ativos (com corridas recentes)
        active_drivers = driver_stats[driver_stats['races'] >= 10].copy()
        active_drivers['win_rate'] = active_drivers['wins'] / active_drivers['races']
        active_drivers['points_per_race'] = active_drivers['total_points'] / active_drivers['races']
        
        print(f"Pilotos ativos analisados: {len(active_drivers)}")
        
        # Criar modelo simples baseado em características dos pilotos
        features = ['avg_position', 'avg_points', 'avg_grid', 'win_rate', 'points_per_race']
        X = active_drivers[features].fillna(0)
        
        # Target: pilotos que ganharam ao menos 1 corrida
        y = (active_drivers['wins'] > 0).astype(int)
        
        # Treinar modelo simples
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        
        # Calcular "potencial de vitória" para cada piloto
        win_potential = model.predict_proba(X)[:, 1]
        active_drivers['win_potential'] = win_potential
        
        # Simular temporada 2025 (23 corridas)
        championship_points = {}
        total_wins = {}
        
        np.random.seed(42)
        for driver_id in active_drivers.index:
            stats = active_drivers.loc[driver_id]
            
            # Calcular pontos esperados por corrida baseado no histórico
            base_points = max(stats['avg_points'], 1)
            potential_multiplier = 1 + stats['win_potential']
            
            # Simular 23 corridas
            season_points = 0
            season_wins = 0
            
            for race in range(23):
                # Probabilidade de vitória baseada no potencial
                win_prob = min(stats['win_potential'] * 0.8, 0.5)  # Max 50% por corrida
                
                if np.random.random() < win_prob:
                    # Vitória
                    race_points = 25
                    season_wins += 1
                else:
                    # Outras posições baseadas no histórico
                    if stats['avg_position'] <= 5:
                        race_points = np.random.choice([18, 15, 12, 10, 8, 6, 4, 2, 1, 0], 
                                                     p=[0.25, 0.2, 0.15, 0.1, 0.1, 0.08, 0.06, 0.04, 0.02, 0.0])
                    elif stats['avg_position'] <= 10:
                        race_points = np.random.choice([15, 12, 10, 8, 6, 4, 2, 1, 0], 
                                                     p=[0.1, 0.15, 0.15, 0.15, 0.15, 0.1, 0.1, 0.05, 0.05])
                    else:
                        race_points = np.random.choice([8, 6, 4, 2, 1, 0], 
                                                     p=[0.05, 0.1, 0.15, 0.2, 0.2, 0.3])
                
                season_points += race_points
            
            championship_points[driver_id] = season_points
            total_wins[driver_id] = season_wins
        
        # Criar DataFrame de resultados
        results_df = pd.DataFrame({
            'driver_id': list(championship_points.keys()),
            'points': list(championship_points.values()),
            'wins': list(total_wins.values())
        })
        
        # Merge com nomes dos pilotos
        results_df = results_df.merge(
            drivers[['driverId', 'forename', 'surname', 'code']], 
            left_on='driver_id', right_on='driverId'
        )
        
        # Ordenar por pontos
        results_df = results_df.sort_values('points', ascending=False).reset_index(drop=True)
        
        # Exibir resultados
        print("\n🏆 TOP 15 CANDIDATOS AO TÍTULO F1 2025 🏆")
        print("="*60)
        
        for i, row in results_df.head(15).iterrows():
            code = row['code'] if pd.notna(row['code']) else '???'
            name = f"{row['forename']} {row['surname']}"
            print(f"{i+1:2d}º {code:3s} {name:25s} | {row['points']:3d} pts | {row['wins']:2d} vitórias")
        
        # Campeão previsto
        champion = results_df.iloc[0]
        champion_code = champion['code'] if pd.notna(champion['code']) else '???'
        champion_name = f"{champion['forename']} {champion['surname']}"
        
        print("\n" + "🏆" * 20)
        print(f"CAMPEÃO PREVISTO F1 2025: {champion_code} - {champion_name}")
        print(f"Pontos previstos: {champion['points']}")
        print(f"Vitórias previstas: {champion['wins']}")
        print("🏆" * 20)
        
        # Análise adicional
        print(f"\n📊 ANÁLISE ESTATÍSTICA:")
        print(f"• Margem para o 2º lugar: {champion['points'] - results_df.iloc[1]['points']} pontos")
        print(f"• Total de pontos do top 3: {results_df.head(3)['points'].sum()}")
        print(f"• Média de vitórias do top 5: {results_df.head(5)['wins'].mean():.1f}")
        
        # Top 3 mais prováveis
        print(f"\n🥇 PÓDIO MAIS PROVÁVEL:")
        for i, row in results_df.head(3).iterrows():
            medals = ['🥇', '🥈', '🥉']
            code = row['code'] if pd.notna(row['code']) else '???'
            name = f"{row['forename']} {row['surname']}"
            print(f"{medals[i]} {code} - {name}")
        
        return results_df
        
    except Exception as e:
        print(f"Erro: {e}")
        return None

if __name__ == '__main__':
    results = predict_f1_champion()
    if results is not None:
        print(f"\n✅ Previsão concluída com sucesso!")
        
        save = input("\nDeseja salvar os resultados? (s/n): ").lower().strip()
        if save in ['s', 'sim', 'y', 'yes']:
            results.to_csv('f1_2025_championship_prediction.csv', index=False)
            print("Resultados salvos em 'f1_2025_championship_prediction.csv'")
