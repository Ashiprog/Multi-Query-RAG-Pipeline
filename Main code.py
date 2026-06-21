import os

import faiss
from dotenv import load_dotenv
from pathlib import Path
from nltk.tokenize import sent_tokenize
import numpy

from openai import OpenAI

load_dotenv()
main_path = Path(__file__).parent
file_path = main_path / "Lightening.txt"

client = OpenAI(api_key=os.environ["MY_API_KEY"])

class Multirag:

    def __init__(self, source_file):
        self.source_file = source_file
        self.full_combined_text_embed = []
        self.combined_text_list = []

    def three_queries_list(self, query):
        prompt = f"Take this query {query} and generate 3 similar queries.Return the answers in 3 different lines"
        three_queries_full = client.responses.create(model="gpt-4.1-mini", input=prompt)
        three_queries_only = three_queries_full.output[0].content[0].text
        three_queries_list = three_queries_only.split("\n")
        three_queries_list.append(query)

        return three_queries_list

    def create_embedding(self, query):
        create_embed = client.embeddings.create(model="text-embedding-3-small", input=query)
        only_embed = create_embed.data[0].embedding
        return only_embed

    def chunk_embeddings(self):
        all_chunks_embeds = []
        all_chunks = []
        with open(self.source_file, "r") as lt:
            whole_file = lt.read()
            mod_file = sent_tokenize(whole_file)
            print(len(mod_file))
            window = 4
            i = 0
            while i < len(mod_file):
                chunk_join = ".".join(mod_file[i:i + window])
                all_chunks.append(chunk_join)
                i = i + window - 1
            for c in all_chunks:
                embed = self.create_embedding(c)
                all_chunks_embeds.append((c, embed))
        return all_chunks_embeds

    def FAISS_part(self, three_queries_list, all_chunks_embeds):
        only_chunks = []
        only_chunk_embed = []
        final_chunks_list = []
        for c, e in all_chunks_embeds:
            only_chunks.append(c)
            only_chunk_embed.append(e)
        embedding_array = numpy.array(only_chunk_embed).astype("float32")
        dimension = len(embedding_array[0])
        no_of_neighbours = 10
        index = faiss.IndexHNSWFlat(dimension, no_of_neighbours)
        index.add(embedding_array)

        for q in three_queries_list:
            q_embed = self.create_embedding(q)
            q_array = numpy.array(q_embed).astype("float32")
            distance, indices = index.search(q_array.reshape(1, -1), 3)
            for i in indices[0]:
                if only_chunks[i] not in final_chunks_list:
                    final_chunks_list.append(only_chunks[i])
                else:
                    pass
        return final_chunks_list

    def re_ranking(self, query, final_chunks_list):
        prompt = f" Take the {query} and take these chunks{final_chunks_list} and return in different lines in the order of most relevant chunk at the top"

        re_rank_full = client.responses.create(model="gpt-4.1-mini", input=prompt)
        re_rank_only = re_rank_full.output[0].content[0].text

        return re_rank_only

    def final_answer(self, query, re_rank_bits, memory_rag):
        prompt = f" Take this query {query} and take this past relevant memory{memory_rag} and take this {re_rank_bits} as the source. Now give me an answer for this query using only this source and relevant past data.Give Need more information if answer cannot be found using this source."
        final_answer_full = client.responses.create(model="gpt-4.1-mini", input=prompt)
        final_answer_only = final_answer_full.output[0].content[0].text
        return (final_answer_only)

    def memory_rag(self, query, final_answer):
        self.combined_text = f"{query}:{final_answer}"
        self.combined_text_list.append(self.combined_text)
        combined_text_embed = self.create_embedding(self.combined_text)
        self.full_combined_text_embed.append(combined_text_embed)
        full_combined_numpy_array = numpy.array(self.full_combined_text_embed).astype("float32")
        dimension = len(full_combined_numpy_array[0])
        index = faiss.IndexFlatL2(dimension)
        index.add(full_combined_numpy_array)
        query_embed = self.create_embedding(query)
        query_numpy = numpy.array(query_embed).astype("float32")
        distances, indices = index.search(query_numpy.reshape(1, -1), 3)
        top_memory = []
        for i in indices[0]:
            top_memory.append(self.combined_text_list[i])
        return top_memory

    def evaluate_answer(self):
        test_data = [{'query': "What is a lightening?", "must_contain": ["Lightning", "spark", "electricity"]},
                     {"query": "Why does it happen?", "must_contain": ["electrical", "charges"]},
                     {"query": "Precautions during it", "must_contain": ["light", "sparks"]},
                     {"query": "What is AWS?", "expected_output": "need more information"}]
        for td in test_data:
            test_query = td["query"]
            result = main_func(test_query, past_bits)
            if "must_contain" in td:
                if all(words in result for words in td["must_contain"]):
                    print("Pass")
                else:
                    print("Fail")
            elif "expected_output" in td:
                if "need more information" in result:
                    print("Pass")
                else:
                    print("Fail")


mul = Multirag(file_path)
past_bits = []


def main_func(query, past_bits):
    three_queries = mul.three_queries_list(query)
    chunk_embedding = mul.chunk_embeddings()
    top_chunks = (mul.FAISS_part(three_queries, chunk_embedding))

    re_rank_bits = mul.re_ranking(query, top_chunks)

    final_answer = mul.final_answer(query, re_rank_bits, past_bits)
    past_bits = mul.memory_rag(query, final_answer)
    print(final_answer)
    return final_answer

mul.evaluate_answer()

while True:
    query = input('Please enter your query')
    main_func(query, past_bits)



