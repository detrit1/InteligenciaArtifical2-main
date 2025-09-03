#!/usr/bin/env python3
# run_f1_prediction.py
# Script simplificado para executar no diretório atual

import os
import sys

# Primeiro, vamos treinar o modelo
print("🏁 EXECUTANDO PREVISÃO F1 2025 🏁")
print("=" * 40)

# Verificar se estamos no diretório correto
required_files = ['races.csv', 'results.csv', 'drivers.csv']
missing_files = [f for f in required_files if not os.path.exists(f)]

if missing_files:
    print("ERRO: Arquivos não encontrados:", missing_files)
    print("Certifique-se de executar este script no diretório 'archive'")
    sys.exit(1)

print("Arquivos encontrados. Iniciando...")

# Executar treinamento
print("\n1. Treinando modelo...")
os.system('python main_f1_mlp.py')

# Verificar se o modelo foi criado
if not os.path.exists('models/f1_mlp_sklearn.joblib'):
    print("ERRO: Modelo não foi criado com sucesso")
    sys.exit(1)

print("\n2. Fazendo previsão para 2025...")
os.system('python predict_f1_2025.py')

print("\n✅ Previsão concluída!")
