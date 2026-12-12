"""One-off helper that wrote eval/golden_dataset.json from a compact table.
Kept so the dataset's origin is transparent; edit the JSON directly from now on."""
import json
from pathlib import Path

A = [  # (source_doc, question, reference_answer, evidence)
("attention_machine_learning", "Who studied selective attention in hearing in 1953, known as the cocktail party effect?", "Colin Cherry.", "In 1953, Colin Cherry studied selective attention in the context of audition"),
("attention_machine_learning", "What model of attention did Donald Broadbent propose in 1958?", "The filter model of attention.", "In 1958, Donald Broadbent proposed the filter model of attention"),
("attention_machine_learning", "How does flash attention reduce GPU memory usage?", "It splits the attention computation into smaller blocks that fit in the GPU's fast on-chip memory, so large intermediate matrices do not need to be stored.", "partitioning the attention computation into smaller blocks that fit into the GPU's faster on-chip memory"),
("attention_machine_learning", "How does the size of the attention matrix grow with the length of the input?", "It is proportional to the square of the number of input tokens.", "The size of the attention matrix is proportional to the square of the number of input tokens"),
("bert_language_model", "What three components make up BERT's embedding layer?", "Token type embeddings, position embeddings and segment type embeddings.", "token type embeddings, position embeddings, and segment type embeddings"),
("bert_language_model", "Does BERT use absolute or relative position embeddings?", "Absolute position embeddings.", "BERT uses absolute position embeddings"),
("bert_language_model", "Who were the original authors of BERT?", "Google researchers Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova.", "Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova"),
("bert_language_model", "When did Google start using BERT for English-language search queries?", "On October 25, 2019, for searches within the US.", "On October 25, 2019, Google announced that they had started applying BERT models to English-language search queries"),
("convolutional_neural_network", "Why does sharing filters between neurons reduce a CNN's memory footprint?", "A single bias and a single weight vector are used across all receptive fields that share the filter.", "a single bias and a single vector of weights are used across all receptive fields that share that filter"),
("convolutional_neural_network", "What are the two most common types of pooling in CNNs?", "Max pooling and average pooling.", "max pooling and average pooling are the most common"),
("convolutional_neural_network", "What actually causes downsampling in a pooling layer?", "The stride (a stride greater than 1).", "the stride is what actually causes the downsampling"),
("convolutional_neural_network", "In video classification, what is added after a CNN to capture dependencies between frames?", "Long short-term memory (LSTM) recurrent units.", "Long short-term memory (LSTM) recurrent units are typically incorporated after the CNN"),
("fine_tuning_deep_learning", "What does it mean for layers to be frozen during fine-tuning?", "They are not changed during backpropagation.", "not changed during backpropagation"),
("fine_tuning_deep_learning", "What are adapters in fine-tuning?", "Lightweight modules inserted into a model's architecture, with far fewer parameters than the model, that allow parameter-efficient fine-tuning.", "lightweight modules inserted into the model's architecture"),
("fine_tuning_deep_learning", "Fine-tuning is considered a form of which kind of learning?", "Transfer learning.", "It is considered a form of transfer learning"),
("generative_pre_trained_transformer", "On which text corpus was GPT-1 pre-trained?", "BookCorpus.", "used generative pre-training (GP) on BookCorpus"),
("generative_pre_trained_transformer", "Which part of the transformer architecture do GPT models use?", "Only the decoder part.", "GPT models use only the decoder part of the transformer architecture"),
("generative_pre_trained_transformer", "What did OpenAI change in its brand guidelines in April 2023?", "Businesses using its API could no longer include \"GPT\" in their product names or branding.", "would no longer be able to include \"GPT\" in such names or branding"),
("hallucination_artificial_intelligence", "Why did Usama Fayyad criticize the term hallucination?", "Because it misleadingly personifies large language models and is vague.", "criticized it because it misleadingly personifies large language models and is vague"),
("hallucination_artificial_intelligence", "What image generation incident led Google to pause generating images of people in Gemini?", "Gemini depicted Nazi German soldiers as people of color.", "Gemini depicted Nazi German soldiers as people of color"),
("hallucination_artificial_intelligence", "Why have academic librarians seen a higher workload because of AI hallucinations?", "They spend more time verifying the accuracy of references.", "significant increase in workload related to verifying the accuracy of references"),
("information_retrieval", "Which 1945 article popularized the idea of using computers to search for information?", "As We May Think, by Vannevar Bush.", "As We May Think by Vannevar Bush in 1945"),
("information_retrieval", "Who formed the first large information retrieval research group in the 1960s?", "Gerard Salton.", "the first large information retrieval research group was formed by Gerard Salton"),
("information_retrieval", "How do set-theoretic retrieval models represent documents?", "As sets of words or phrases.", "Set-theoretic models represent documents as sets of words or phrases"),
("information_retrieval", "What was MEDLARS?", "The National Library of Medicine's Medical Literature Analysis and Retrieval System, the first major machine-readable database and batch-retrieval system.", "the first major machine-readable database and batch-retrieval system"),
("large_language_model", "How much did it cost to train GPT-2 in 2019?", "$50,000.", "in 2019 cost $50,000"),
("large_language_model", "How much did training PaLM cost?", "$8 million (in 2022).", "in 2022 cost $8 million"),
("large_language_model", "In a model name like \"320B-A18B\", what does \"A18B\" mean?", "18 billion of the parameters are active per forward pass (mixture-of-experts).", "of which 18 billion are active per forward pass"),
("large_language_model", "What evidence shows that LLMs can have a conformity bias?", "LLMs answering multiple-choice questions showed conformity when they saw how other alleged participants answered.", "LLMs that were asked to answer multiple-choice questions showed conformity"),
("okapi_bm25", "What does \"BM\" stand for in BM25?", "Best matching.", "BM is an abbreviation of best matching"),
("okapi_bm25", "Where was the Okapi information retrieval system implemented?", "At London's City University, in the 1980s and 1990s.", "implemented at London's City University in the 1980s and 1990s"),
("okapi_bm25", "What values are usually chosen for BM25's k1 and b parameters?", "k1 between 1.2 and 2.0, and b = 0.75.", "usually chosen, in absence of an advanced optimization"),
("okapi_bm25", "What ranking functions does BM25 turn into when b is 1 or 0?", "BM11 when b = 1 and BM15 when b = 0.", "known as BM11 (for b=1) and BM15 (for b=0)"),
("okapi_bm25", "What weakness of standard BM25 does BM25+ fix?", "Document-length normalization of term frequency is not properly lower-bounded, so long matching documents can score as low as short documents without the term.", "is not properly lower-bounded"),
("overfitting", "What principle do Burnham and Anderson say one should follow to avoid overfitting?", "The Principle of Parsimony.", "adhere to the \"Principle of Parsimony\""),
("overfitting", "What combination of bias and variance is a sign of underfitting?", "High bias and low variance.", "A sign of underfitting is that there is a high bias and low variance"),
("prompt_engineering", "What is context engineering?", "A process focused on the context that accompanies user prompts (system instructions, retrieved knowledge, tool definitions, conversation summaries, task metadata) to improve reliability, provenance and token efficiency.", "Context engineering is a related process that focuses on the context elements that accompany user prompts"),
("prompt_engineering", "What do automated prompt engineering methods analyze to refine prompts?", "Model gradients, reinforcement feedback or evolutionary processes.", "analyzing model gradients, reinforcement feedback, or evolutionary processes"),
("random_forest", "Who first proposed random decision forests, and when?", "Salzberg and Heath, in 1993.", "first proposed by Salzberg and Heath in 1993"),
("random_forest", "What is feature bagging in random forests?", "Selecting a random subset of the features at each candidate split.", "selects, at each candidate split in the learning process, a random subset of the features"),
("random_forest", "What minimum node size do the inventors of random forests recommend for regression?", "5 (with p/3 features per split).", "with a minimum node size of 5 as the default"),
("random_forest", "Who first noticed the link between random forests and kernel methods?", "Leo Breiman.", "Leo Breiman was the first person to notice the link between random forest and kernel methods"),
("recurrent_neural_network", "Who introduced LSTM, and in which year?", "Sepp Hochreiter and Jürgen Schmidhuber, in 1997.", "introduced by Sepp Hochreiter and Jürgen Schmidhuber in 1997"),
("recurrent_neural_network", "Who introduced the Elman network, and when?", "Jeffrey Elman, in 1990.", "introduced by Jeffrey Elman in 1990"),
("recurrent_neural_network", "What is teacher forcing when training sequence models?", "The decoder is given the correct output sequence so far when generating the next entry.", "Teacher forcing makes it so that the decoder uses the correct output sequence"),
("reinforcement_learning_from_human_feedback", "How is human feedback most commonly collected for RLHF?", "By asking humans to rank instances of the model's behavior.", "prompting humans to rank instances of the agent's behavior"),
("reinforcement_learning_from_human_feedback", "What is the first step in training the policy model in RLHF?", "Supervised fine-tuning (SFT).", "The first step in its training is supervised fine-tuning (SFT)"),
("reinforcement_learning_from_human_feedback", "What method did Mohri and Zhong propose to improve on DPO?", "Structure-aware DPO (SA-DPO), which requires a margin between the scores of the two responses.", "proposed structure-aware DPO (SA-DPO)"),
("retrieval_augmented_generation", "What did Google's Bard get wrong in its first demonstration?", "It gave incorrect information about the James Webb Space Telescope.", "provided incorrect information about the James Webb Space Telescope"),
("retrieval_augmented_generation", "What trade-off does chunk size involve in RAG?", "A trade-off between focused retrieval and contextual completeness.", "Chunk size involves a trade-off between focused retrieval and contextual completeness"),
("retrieval_augmented_generation", "How does hybrid search help when vector search misses key facts?", "It also runs a traditional full-text search and combines those results with the vector search results before generation.", "One way to mitigate this is to do a traditional text search"),
("tf_idf", "Who conceived inverse document frequency, and when?", "Karen Spärck Jones, in 1972.", "Karen Spärck Jones (1972) conceived a statistical interpretation of term-specificity"),
("tf_idf", "Did tf-idf improve citation weighting compared with simple citation counts?", "No, researchers found no improvement over a simple citation-count weight.", "researchers could find no improvement over a simple citation-count weight"),
("transformer_deep_learning", "When was the paper \"Attention Is All You Need\" submitted to arXiv?", "On 12 June 2017.", "submitted to arXiv on 2017-06-12"),
("transformer_deep_learning", "What are the two main components of a transformer encoder layer?", "A self-attention mechanism and a feed-forward layer.", "a self-attention mechanism and a feed-forward layer"),
("transformer_deep_learning", "How does multi-query attention reduce the size of the KV cache?", "By sharing the key and value projections across attention heads.", "Sharing key and value projections across heads reduces the size of the KV cache"),
("vector_database", "What kind of search algorithms do vector databases typically implement?", "Approximate nearest neighbor algorithms.", "implement approximate nearest neighbor algorithms"),
("word_embedding", "Name two software tools for training word embeddings.", "For example Word2vec and GloVe (also fastText, Gensim, ELMo and others).", "Tomáš Mikolov's Word2vec, Stanford University's GloVe"),
("word_embedding", "What did most new word embedding techniques rely on after about 2005?", "A neural network architecture.", "Most new word embedding techniques after about 2005 rely on a neural network architecture"),
]

U = [  # questions the corpus cannot answer: the system must refuse
"What is the default chunk size used by LlamaIndex?",
"How many parameters does the smallest Llama 3.2 model have?",
"What default port does a Weaviate server listen on?",
"In what year was the vector database company Pinecone founded?",
"What is the default maximum tree depth in XGBoost?",
"Who created the LangChain framework?",
"Who won the 2022 FIFA World Cup?",
"What are the ingredients of spaghetti carbonara?",
"Who is the CEO of Anthropic?",
"How many layers does ResNet-50 have?",
"What does the name of the FAISS library stand for?",
]

items = []
for i, (doc, q, a, ev) in enumerate(A, 1):
    items.append({"id": f"a{i:03d}", "question": q, "answerable": True, "source_doc": doc,
                  "evidence": ev, "reference_answer": a, "verified": False})
for i, q in enumerate(U, 1):
    items.append({"id": f"u{i:03d}", "question": q, "answerable": False, "source_doc": None,
                  "evidence": None, "reference_answer": None, "verified": False})

out = Path(__file__).resolve().parent.parent / "eval" / "golden_dataset.json"
out.write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {len(items)} items ({len(A)} answerable, {len(U)} unanswerable) to {out}")
