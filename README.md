# Mini-projetos de Inteligência Artificial

Três mini-projetos de classificação, cada um com seu relatório em LaTeX (`relatorio/`).

| Pasta | Tema | Dados |
|---|---|---|
| `01/` | SVM, regressão logística e k-NN | CDC Diabetes (OpenML 46841) e Dry Bean (UCI) |
| `02/` | Árvore de decisão, floresta aleatória e XGBoost | os mesmos do 01 |
| `03/` | MLP e CNN (LeNet) em PyTorch | MNIST |

O `02` importa módulos do `01`, então os dois ficam juntos.

## Como executar

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # 01 e 02
cd 01 && sh roda.sh                      # baixa os dados; a busca da SVM no CDC leva ~7 h
pip install -r ../03/requirements.txt  # só para a versão em torch
python torch_modelos.py                  # SVM e regressão logística em torch
python tabelas.py                        # tabelas do relatório
cd ../02 && sh roda.sh && python tabelas.py
```

O `03` tem ambiente próprio (`03/requirements.txt`, PyTorch com CUDA 12.6):
`python main.py mlp`, `python main.py cnn`, `python analise.py` e `python tabelas.py`.
Há uma GPU opcional; o modo determinístico
está ligado, então duas execuções dão o mesmo resultado.

Os dados são baixados na primeira execução para `data/` (fora do controle de versão).
Para compilar um relatório: `cd 01/relatorio && pdflatex relatorio.tex` (duas vezes).

## Sobre o histórico de commits

Não usei controle de versão durante o desenvolvimento, entre 3 e 7 de dezembro de 2026.
Os commits foram montados depois, a partir dos arquivos finais, separados por tema para
facilitar a leitura. As datas são as da última modificação de cada arquivo, e as versões
intermediárias não existiram como aparecem. Os commits posteriores à publicação são o
registro real das alterações.

## Uso de inteligência artificial

O Claude (Anthropic) foi usado como apoio na escrita do código e na redação dos relatórios,
conforme a declaração no final de cada relatório.
