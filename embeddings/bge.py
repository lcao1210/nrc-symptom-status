import os

import faiss
import numpy as np

from configs.model_config import BASE_DIR, BGE_MODEL_PATH, BGE_RERANKER_MODEL_PATH, DATA_DIR
from embeddings.flag_models import FlagModel, FlagReranker


class BGE:
    def __init__(self, use_cuda=True, corpus_lst=None):
        self.corpus_lst = corpus_lst
        self.flag_model = FlagModel(model_name_or_path=BGE_MODEL_PATH, use_cuda=use_cuda)
        self.reranker = FlagReranker(model_name_or_path=BGE_RERANKER_MODEL_PATH, use_cuda=use_cuda)

    def set_corpus_lst(self, corpus_lst):
        self.corpus_lst = corpus_lst

    def encode_corpus_embeddings(self, corpus_name):
        corpus = []
        corpus_path = os.path.join(DATA_DIR, "norm", f"{corpus_name}.txt")
        np_path = os.path.join(DATA_DIR, "norm", f"{corpus_name}.npy")
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f.readlines():
                corpus.append(line.strip())
        self.corpus_embeddings = self.flag_model.encode_corpus(corpus, batch_size=32)
        np.save(np_path, self.corpus_embeddings)

    def load_corpus(self):
        corpus = []
        for corpus_name in self.corpus_lst:
            corpus_path = os.path.join(DATA_DIR, "norm", f"{corpus_name}.txt")
            with open(corpus_path, "r", encoding="utf-8") as f:
                for line in f.readlines():
                    corpus.append(line.strip())
        return corpus

    def load_corpus_embeddings(self):
        corpus_embeddings = []
        for corpus_name in self.corpus_lst:
            np_path = os.path.join(DATA_DIR, "norm", f"{corpus_name}.npy")
            corpus_embeddings.append(np.load(np_path))
        corpus_embeddings = np.concatenate(corpus_embeddings, axis=0)
        return corpus_embeddings

    def load_db(self):
        self.corpus = self.load_corpus()
        self.corpus_embeddings = self.load_corpus_embeddings()
        self.faiss_index = faiss.IndexFlatIP(self.corpus_embeddings.shape[1])
        self.faiss_index.add(self.corpus_embeddings)

    def search(self, query, top_k=10):
        query = [query] if isinstance(query, str) else query
        self.flag_model.query_instruction_for_retrieval = "为这个句子生成表示以用于检索相关文章："
        query_embedding = self.flag_model.encode_queries(query)
        res_distance, res_index = self.faiss_index.search(query_embedding, top_k)
        return res_distance[0].tolist(), res_index[0].tolist()

    def similarity(self, query, sentence):
        query = [query] if isinstance(query, str) else query
        sentence = [sentence] if isinstance(sentence, str) else sentence
        self.flag_model.query_instruction_for_retrieval = "为这个句子生成表示以用于检索相关文章："
        query_embedding = self.flag_model.encode_queries(query)
        sentence_embedding = self.flag_model.encode_corpus(sentence)
        res = np.dot(query_embedding, sentence_embedding.T)
        return res.tolist()[0][0]

    def qa_similarity(self, query, ques_lst):
        query = [query] if isinstance(query, str) else query
        self.flag_model.query_instruction_for_retrieval = None
        query_embedding = self.flag_model.encode_queries(query)
        if isinstance(ques_lst[0], str):
            ques_vec_lst = self.flag_model.encode_corpus(ques_lst)
        else:
            ques_vec_lst = ques_lst
        res = np.dot(query_embedding, ques_vec_lst.T).tolist()[0]
        res = sorted(enumerate(res), key=lambda x: x[1], reverse=True)
        return res

    def rerank(self, query, sentences, top_k=3):
        pairs = [(query, sentence) for sentence in sentences]
        scores = self.reranker.compute_score(pairs)
        result_pairs = sorted(zip(scores, sentences), key=lambda x: x[0], reverse=True)
        result = [sentence for score, sentence in result_pairs[:top_k]]
        scores = [score for score, sentence in result_pairs[:top_k]]
        return result, scores
