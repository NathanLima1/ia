import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

universo_preco = np.arange(0, 121, 1)
universo_qualidade = np.arange(0, 11, 1)
universo_atratividade = np.arange(0, 1.01, 0.01)

preco = ctrl.Antecedent(universo_preco, 'preco')
qualidade = ctrl.Antecedent(universo_qualidade, 'qualidade')
atratividade = ctrl.Consequent(universo_atratividade, 'atratividade')

preco['barato'] = fuzz.trapmf(universo_preco, [0, 0, 20, 50])
preco['acessivel'] = fuzz.trimf(universo_preco, [40, 60, 80])
preco['caro'] = fuzz.trapmf(universo_preco, [70, 90, 120, 120])

qualidade['ruim'] = fuzz.trapmf(universo_qualidade, [0, 0, 2, 5])
qualidade['boa'] = fuzz.trimf(universo_qualidade, [4, 6, 8])
qualidade['excelente'] = fuzz.trapmf(universo_qualidade, [7, 9, 10, 10])

atratividade['muito_baixa'] = fuzz.trimf(universo_atratividade, [0, 0, 0.25])
atratividade['baixa'] = fuzz.trimf(universo_atratividade, [0.15, 0.4, 0.6])
atratividade['media'] = fuzz.trimf(universo_atratividade, [0.4, 0.6, 0.8])
atratividade['alta'] = fuzz.trimf(universo_atratividade, [0.7, 0.9, 1.0])
atratividade['muito_alta'] = fuzz.trimf(universo_atratividade, [0.8, 1.0, 1.0])

regra1 = ctrl.Rule(qualidade['ruim'], atratividade['muito_baixa'])
regra2 = ctrl.Rule(preco['acessivel'] & qualidade['boa'], atratividade['media'])
regra3 = ctrl.Rule(preco['caro'] & qualidade['excelente'], atratividade['alta'])
regra4 = ctrl.Rule(preco['barato'] & qualidade['excelente'], atratividade['muito_alta'])
regra5 = ctrl.Rule(preco['acessivel'] & qualidade['excelente'], atratividade['muito_alta'])
regra6 = ctrl.Rule(preco['barato'] & qualidade['ruim'], atratividade['media'])
regra7 = ctrl.Rule(preco['acessivel'] & qualidade['boa'], atratividade['alta'])
regra8 = ctrl.Rule(preco['caro'] & qualidade['boa'], atratividade['baixa'])

atratividade_ctrl = ctrl.ControlSystem([regra1, regra2, regra3, regra4, regra5, regra6, regra7, regra8])
atratividade_simulador = ctrl.ControlSystemSimulation(atratividade_ctrl)

INPUT_PRECO = 85.0
INPUT_QUALIDADE = 9.5

atratividade_simulador.input['preco'] = INPUT_PRECO
atratividade_simulador.input['qualidade'] = INPUT_QUALIDADE

atratividade_simulador.compute()
indice_final = atratividade_simulador.output['atratividade']

aggregated = atratividade_simulador.output['atratividade']
ctrl_system = atratividade_simulador.ctrl
fig, axs = plt.subplots(1, 3, figsize=(18, 5))

# Preço
ax1 = axs[0]
ax1.plot(universo_preco, preco['barato'].mf, 'r', linewidth=1.5, label='Barato')
ax1.plot(universo_preco, preco['acessivel'].mf, 'g', linewidth=1.5, label='Acessivel')
ax1.plot(universo_preco, preco['caro'].mf, 'b', linewidth=1.5, label='Caro')
ax1.axvline(x=INPUT_PRECO, color='k', linestyle='--', label=f'Entrada: {INPUT_PRECO}')
ax1.set_title('1. Função de Pertinência do Preço')
ax1.set_xlabel('Preço (R$)')
ax1.set_ylabel('Grau de Pertinência (μ)')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.6)

# Qualidade
ax2 = axs[1]
ax2.plot(universo_qualidade, qualidade['ruim'].mf, 'r', linewidth=1.5, label='Ruim')
ax2.plot(universo_qualidade, qualidade['boa'].mf, 'g', linewidth=1.5, label='Boa')
ax2.plot(universo_qualidade, qualidade['excelente'].mf, 'b', linewidth=1.5, label='Excelente')
ax2.axvline(x=INPUT_QUALIDADE, color='k', linestyle='--', label=f'Entrada: {INPUT_QUALIDADE}')
ax2.set_title('2. Função de Pertinência da Qualidade')
ax2.set_xlabel('Qualidade (1-10)')
ax2.set_ylabel('Grau de Pertinência (μ)')
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.6)

# Defuzzificação
ax3 = axs[2]
for label, mf in atratividade.terms.items():
    ax3.plot(universo_atratividade, mf.mf, '--', label=label)
ax3.fill_between(universo_atratividade, 0, aggregated, facecolor='Orange', alpha=0.7)
ax3.plot([indice_final, indice_final], [0, np.max(aggregated)], 'k', linewidth=2.5, label=f'Centroide: {indice_final:.2f}')
ax3.set_title(f'3. Defuzzificação (Saída: {indice_final:.2f})')
ax3.set_xlabel('Atratividade (0-1)')
ax3.set_ylabel('Grau de Pertinência (μ)')
ax3.legend()
ax3.grid(True)


plt.tight_layout()
plt.savefig('graficos_finais_fuzzy.png')
plt.show()