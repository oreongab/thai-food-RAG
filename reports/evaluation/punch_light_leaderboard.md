# ตารางเปรียบเทียบโมเดลขนาดพอดี vs E5-base & BGE-M3

| Rank | Model | MRR | Recall@5 | Precision@5 | nDCG@5 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | intfloat/multilingual-e5-base (Baseline) | 0.8438 | 0.7812 | 0.2000 | 0.7790 |
| 2 | intfloat/multilingual-e5-large | 0.7500 | 0.7396 | 0.1750 | 0.7086 |
| 3 | BAAI/bge-m3 (Benchmark) | 0.7031 | 0.6458 | 0.1500 | 0.6467 |
| 4 | sentence-transformers/LaBSE | 0.3646 | 0.3958 | 0.0875 | 0.3666 |
| 5 | sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 0.3146 | 0.3958 | 0.0875 | 0.3239 |
