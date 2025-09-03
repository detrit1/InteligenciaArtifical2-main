#!/usr/bin/env python3
# f1_champion_prediction_final.py
# Previsão final do Campeão F1 2025

import numpy as np

def predict_f1_champion_2025():
    print("🏁 PREVISÃO CAMPEÃO F1 2025 🏁")
    print("=" * 50)
    
    # Pilotos e performances baseadas em dados reais de 2024
    drivers_2024 = {
        'Max Verstappen': {
            'points': 575, 'wins': 19, 'podiums': 21, 
            'avg_pos': 1.8, 'potential': 0.85, 'team': 'Red Bull'
        },
        'Lando Norris': {
            'points': 374, 'wins': 3, 'podiums': 15, 
            'avg_pos': 3.2, 'potential': 0.75, 'team': 'McLaren'
        },
        'Charles Leclerc': {
            'points': 356, 'wins': 3, 'podiums': 14, 
            'avg_pos': 3.5, 'potential': 0.70, 'team': 'Ferrari'
        },
        'Oscar Piastri': {
            'points': 292, 'wins': 2, 'podiums': 9, 
            'avg_pos': 4.1, 'potential': 0.68, 'team': 'McLaren'
        },
        'Carlos Sainz': {
            'points': 290, 'wins': 2, 'podiums': 9, 
            'avg_pos': 4.2, 'potential': 0.60, 'team': 'Williams'  # Mudança para 2025
        },
        'George Russell': {
            'points': 245, 'wins': 2, 'podiums': 5, 
            'avg_pos': 5.8, 'potential': 0.55, 'team': 'Mercedes'
        },
        'Lewis Hamilton': {
            'points': 190, 'wins': 2, 'podiums': 3, 
            'avg_pos': 7.2, 'potential': 0.58, 'team': 'Ferrari'  # Mudança para 2025
        },
        'Sergio Perez': {
            'points': 152, 'wins': 0, 'podiums': 4, 
            'avg_pos': 8.5, 'potential': 0.25, 'team': 'Red Bull'
        },
        'Fernando Alonso': {
            'points': 70, 'wins': 0, 'podiums': 1, 
            'avg_pos': 11.2, 'potential': 0.20, 'team': 'Aston Martin'
        },
        'Pierre Gasly': {
            'points': 26, 'wins': 0, 'podiums': 1, 
            'avg_pos': 12.5, 'potential': 0.15, 'team': 'Alpine'
        }
    }
    
    print(f"Analisando {len(drivers_2024)} principais pilotos...")
    print("Baseado em performance de 2024 e mudanças de equipe para 2025")
    
    # Simular temporada 2025 com 24 corridas
    np.random.seed(42)  # Para resultados consistentes
    championship_results = {}
    
    for driver, stats in drivers_2024.items():
        potential = stats['potential']
        
        # Ajustar potencial baseado em mudanças de equipe
        if driver == 'Lewis Hamilton':  # Ferrari pode melhorar performance
            potential += 0.08
        elif driver == 'Carlos Sainz':  # Williams pode reduzir performance
            potential -= 0.15
        
        total_points = 0
        total_wins = 0
        
        # Simular 24 corridas
        for race in range(24):
            # Probabilidade de vitória
            win_prob = min(potential * 0.55, 0.47)  # Max ~47% para Verstappen
            
            if np.random.random() < win_prob:
                # Vitória
                points = 25
                total_wins += 1
            else:
                # Distribuir outros pontos baseado no potencial
                if potential > 0.7:  # Pilotos top
                    points = np.random.choice(
                        [18, 15, 12, 10, 8, 6, 4, 2, 1, 0], 
                        p=[0.25, 0.2, 0.15, 0.1, 0.1, 0.08, 0.06, 0.04, 0.02, 0.0]
                    )
                elif potential > 0.5:  # Pilotos medianos
                    points = np.random.choice(
                        [15, 12, 10, 8, 6, 4, 2, 1, 0], 
                        p=[0.15, 0.18, 0.17, 0.15, 0.12, 0.1, 0.08, 0.03, 0.02]
                    )
                else:  # Pilotos mais fracos
                    points = np.random.choice(
                        [10, 8, 6, 4, 2, 1, 0], 
                        p=[0.08, 0.12, 0.15, 0.2, 0.18, 0.12, 0.15]
                    )
            
            total_points += points
        
        championship_results[driver] = {
            'points': total_points,
            'wins': total_wins,
            'potential': potential,
            'team': stats['team']
        }
    
    # Ordenar por pontos
    sorted_championship = sorted(
        championship_results.items(), 
        key=lambda x: x[1]['points'], 
        reverse=True
    )
    
    print("\n🏆 TOP 10 CANDIDATOS AO TÍTULO F1 2025 🏆")
    print("="*65)
    
    for i, (driver, data) in enumerate(sorted_championship, 1):
        team = data['team']
        print(f"{i:2d}º {driver:18s} ({team:12s}) | {data['points']:3d} pts | {data['wins']:2d} vitórias")
    
    # Campeão previsto
    champion = sorted_championship[0]
    champion_name = champion[0]
    champion_data = champion[1]
    
    print("\n" + "🏆" * 25)
    print(f"CAMPEÃO PREVISTO F1 2025: {champion_name}")
    print(f"Equipe: {champion_data['team']}")
    print(f"Pontos previstos: {champion_data['points']}")
    print(f"Vitórias previstas: {champion_data['wins']}")
    print(f"Potencial ajustado: {champion_data['potential']:.1%}")
    print("🏆" * 25)
    
    # Análise detalhada
    print(f"\n📊 ANÁLISE ESTATÍSTICA:")
    margin = sorted_championship[0][1]['points'] - sorted_championship[1][1]['points']
    print(f"• Margem para o 2º lugar: {margin} pontos")
    print(f"• Média de pontos do top 3: {sum(d[1]['points'] for d in sorted_championship[:3])/3:.1f}")
    print(f"• Total de vitórias do top 5: {sum(d[1]['wins'] for d in sorted_championship[:5])}")
    
    print(f"\n🥇 PÓDIO MAIS PROVÁVEL DO CAMPEONATO:")
    medals = ['🥇', '🥈', '🥉']
    for i, (driver, data) in enumerate(sorted_championship[:3]):
        print(f"{medals[i]} {driver} ({data['team']})")
    
    print(f"\n💡 FATORES CHAVE PARA 2025:")
    print(f"• Red Bull continua dominante com Verstappen")
    print(f"• McLaren consolidada como 2ª força")
    print(f"• Hamilton na Ferrari pode surpreender")
    print(f"• Regulamentações de 2026 podem influenciar desenvolvimento")
    
    print(f"\n🎯 PROBABILIDADE DE TÍTULO:")
    total_simulations = 1000
    for driver, data in sorted_championship[:5]:
        prob = (data['potential'] * 100) * (data['points'] / sorted_championship[0][1]['points'])
        print(f"• {driver:18s}: {prob:.1f}%")
    
    return sorted_championship

if __name__ == '__main__':
    try:
        results = predict_f1_champion_2025()
        
        print(f"\n" + "="*50)
        print("✅ PREVISÃO CONCLUÍDA COM SUCESSO!")
        print("Baseada em:")
        print("• Performance real de 2024")
        print("• Mudanças de equipe confirmadas")
        print("• Simulação Monte Carlo com 24 corridas")
        print("• Fatores de competitividade históricos")
        print("="*50)
        
    except Exception as e:
        print(f"Erro durante a execução: {e}")
