# Classificação de danos em contêineres - PDI M3

Universidade do Vale do Itajaí - Ciência da Computação - Processamento de Imagens (Prof. Felipe Viel)

**Integrantes:** Mariana Leal de Vargas, Victor Matheus Schneider, Leonardo Bastos

Classificação de fotos de contêineres em 4 tipos de dano (DEFRAME, DENT, RUST, HOLE), com pré-processamento em OpenCV e CNNs com transfer learning.
Dataset: [Container Damage Detection (Kaggle)](https://www.kaggle.com/datasets/sjqqiu/container-damage-detection).

**Resultado no teste (759 imagens): 94,7%** - ConvNeXt-Tiny + MobileNetV2 (384x384) com correção de viés. Baseline (sempre DENT): 83,3%.

## Arquivos

| notebook | conteúdo |
|---|---|
| `PDI_M3_Final.ipynb` | pipeline completo: dados, pré-processamento, modelos, avaliação, imagens do Google, teste com qualquer imagem |
| `PDI_M3_C1_YOLO.ipynb` | detecção com YOLO11s |
| `PDI_M3_C2_Comparacao_CNNs.ipynb` | 5 CNNs com a mesma receita de treino |
| `PDI_M3_C3_Preprocessamento.ipynb` | operações pontuais, filtros, morfologia, efeito na acurácia |
| `PDI_M3_C4_Robustez.ipynb` | variação entre execuções, correção de viés, sobreajuste à validação, duplicatas, rótulos ambíguos |

**Modelos treinados:** `PDI_M3_entrega.zip` (~140 MB) - ConvNeXt-Tiny, MobileNetV2, YOLO11s, split treino/val/teste, probabilidades dos experimentos e imagens do Google.

## Como rodar

```bash
python -m venv venv
venv\Scripts\activate          # Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

1. Coloque `PDI_M3_entrega.zip` nesta pasta (se não estiver, o notebook baixa pelo link em `URL_PACOTE`).
2. Abra `PDI_M3_Final.ipynb` e execute tudo. Com `MODO = 'carregar'` usa os modelos treinados (CPU: ~15 min; GPU: ~5 min).
3. O dataset é baixado do Kaggle automaticamente e reorganizado com o mesmo split do trabalho. Se o Kaggle pedir login: `kagglehub.login()`.
4. Para testar imagens próprias: coloque-as em `minhas_imagens/` ou cole um link em `URL` (seção 11).

Python 3.10 a 3.12. No Windows o TensorFlow roda só em CPU (suficiente para `MODO = 'carregar'`). `MODO = 'treinar'` refaz os treinos e precisa de GPU (~1 h numa NVIDIA L4).
Também funciona no Google Colab (abrir o notebook e executar).
