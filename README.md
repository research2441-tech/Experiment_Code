# Experiments for the thesis (independent evaluations, Chapters 4 to 6)

Run every program from this folder. Python 3.10 or later with numpy, scipy, pandas, pyarrow, scikit-learn, jax and zstandard, plus gcc/g++.

    mkdir -p data/rp data/wa crawl
    gcc -Ofast -march=native -shared -fPIC -o opt.so opt.c -lm
    g++ -O3 -march=native -std=c++17 -include array -o crawl.bin crawl.cpp

## Data
- data/rp/000 ... : public_v2.json from https://doi.org/10.5281/zenodo.3477932, whole or split into parts in name order (names start with 0)
- data/cc0.parquet, data/cc1.parquet: first two parts of https://huggingface.co/datasets/vblagoje/cc_news
- data/wa/{train,validation,test}.parquet: https://huggingface.co/datasets/cyanic-selkie/wikianc-en
- data/wn.parquet: Open English WordNet 2023 synsets (jon-tow/open-english-wordnet-synset-2023 on Hugging Face)

## Chapter 4
logs2.py, feat.py, main4.py (balanced), nosm4.py (natural mix), sens4.py, more4.py (drift, imitation, time), extra4.py

## Chapter 5
prep_news.py, dd.py, fp.py, net2.py (also writes the reference fingerprints), rp.py, abl5.py, base5.py, coll5.py, extra5.py, dhe.py, mqse.py

## Chapter 6
graph.py, world.py, topic.py, then crawls with `TAG=<name> ./crawl.bin <policy> <run> 10000 300`
(0 breadth-first, 1 random, 2 page relevance, 3 PageRank, 4 weighted sum with W3=a,b,c, 5 original, 6 centred, 7 no repair; MASK=3 leaves out link importance).
an6.py expects tags 0-7, 5m3, 6m3 (runs 0-9) and wIJK for weights I/6,J/6,K/6 (runs 0-2). Then extra6.py, wtext.py, pipe6.py, emu6.py.
