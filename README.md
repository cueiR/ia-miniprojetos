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

Os commits foram organizados depois de o código estar pronto, em passos pequenos e
temáticos (um módulo, os resultados de um método, uma seção do relatório). O desenvolvimento
real foi iterativo, com ajustes de grade, protocolo e texto que não aparecem como commits
separados. A data de cada commit é a da última modificação dos arquivos que ele inclui
(3 a 6 de dezembro de 2026), e não a de quando o commit foi criado; por isso, versões
intermediárias dos arquivos (por exemplo, o relatório seção por seção) são reconstruídas e
não existiram como tais. Cada commit traz só o conjunto de arquivos descrito na mensagem,
mas não foi testado isoladamente. Alguns commits de resultados (tabelas, figuras) são
maiores porque são arquivos gerados pelo código.

## Uso de inteligência artificial

O Claude (Anthropic) foi usado como apoio na escrita do código e na redação dos relatórios,
conforme a declaração no final de cada relatório.
