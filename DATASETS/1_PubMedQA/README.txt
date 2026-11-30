[PubMedQA Dataset Overview]
Total Samples: 1,000 expert-labeled biomedical QA pairs
Columns:
 - pmid: PubMed ID of the research paper
 - question: The biomedical research question
 - context_abstract: Research abstract without conclusion (used as evidence for RAG)
 - long_answer: The actual conclusion from the paper
 - ground_truth: Final decision (yes: 552, no: 338, maybe: 110)
Use Case: Primary biomedical reasoning benchmark for Plain LLM vs RAG testing.
