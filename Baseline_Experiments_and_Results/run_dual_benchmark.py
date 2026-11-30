import os
import time
import json
import pandas as pd
import google.generativeai as genai

# Setup API Key & Model
with open('api_key.txt', 'r', encoding='utf-8') as f:
    api_key = f.read().strip()

genai.configure(api_key=api_key)
model = genai.GenerativeModel('models/gemini-flash-lite-latest')

os.makedirs('results', exist_ok=True)

# =====================================================================
# 1. TEST PUBMEDQA (20 SAMPLES)
# =====================================================================
print("=====================================================================")
print(" [PART 1/2] BENCHMARKING ON PUBMEDQA (20 SAMPLES)")
print(" Comparing: Plain LLM (Zero-shot) vs Context-Grounded (RAG Baseline)")
print("=====================================================================")

pqa_df = pd.read_csv('DATASETS/1_PubMedQA/pubmedqa_clean.csv')
num_pqa = 20
pqa_results = []

for i in range(num_pqa):
    row = pqa_df.iloc[i]
    q = row['question']
    ctx = row['context_abstract']
    truth = str(row['ground_truth']).lower().strip()
    
    print(f"\n[PubMedQA {i+1}/{num_pqa}] PMID: {row['pmid']}")
    print(f"Q: {q[:80]}...")
    print(f"Ground Truth: {truth.upper()}")
    
    # 1. Plain LLM
    plain_prompt = f"""You are a biomedical expert. Answer the following medical research question with ONLY ONE word: 'yes', 'no', or 'maybe'.
Question: {q}
Answer:"""
    try:
        res_plain = model.generate_content(plain_prompt)
        p_ans = res_plain.text.strip().lower().replace('.', '').replace('*', '').split()[0]
    except Exception as e:
        p_ans = "error"
    time.sleep(3)
    
    # 2. Context-Grounded LLM
    grounded_prompt = f"""You are a biomedical expert. Read the evidence context below and answer the research question based ONLY on the evidence.
Respond with ONLY ONE word: 'yes', 'no', or 'maybe'.

Evidence Context:
{ctx}

Question:
{q}

Answer:"""
    try:
        res_grounded = model.generate_content(grounded_prompt)
        g_ans = res_grounded.text.strip().lower().replace('.', '').replace('*', '').split()[0]
    except Exception as e:
        g_ans = "error"
    time.sleep(3)
    
    p_corr = (p_ans == truth)
    g_corr = (g_ans == truth)
    
    print(f" -> Plain LLM: {p_ans.upper()} ({'CORRECT' if p_corr else 'WRONG'})")
    print(f" -> Grounded:  {g_ans.upper()} ({'CORRECT' if g_corr else 'WRONG'})")
    
    pqa_results.append({
        'pmid': row['pmid'],
        'question': q,
        'ground_truth': truth,
        'plain_pred': p_ans,
        'plain_correct': p_corr,
        'grounded_pred': g_ans,
        'grounded_correct': g_corr
    })

pqa_res_df = pd.DataFrame(pqa_results)
pqa_plain_acc = (pqa_res_df['plain_correct'].sum() / num_pqa) * 100
pqa_grounded_acc = (pqa_res_df['grounded_correct'].sum() / num_pqa) * 100
pqa_res_df.to_csv('results/pubmedqa_20samples_results.csv', index=False, encoding='utf-8')

# =====================================================================
# 2. TEST MEDQA USMLE (20 SAMPLES)
# =====================================================================
print("\n=====================================================================")
print(" [PART 2/2] BENCHMARKING ON MEDQA (USMLE CLINICAL EXAM - 20 SAMPLES)")
print(" Evaluating: Diagnostic Reasoning & Question-Answering Accuracy")
print("=====================================================================")

medqa_df = pd.read_csv('DATASETS/4_MedQA_USMLE/medqa_usmle_test.csv')
num_medqa = 20
medqa_results = []

for i in range(num_medqa):
    row = medqa_df.iloc[i]
    q = row['question']
    opts_raw = row['options']
    truth_ans = str(row['answer']).strip()
    truth_idx = str(row['answer_idx']).strip().upper()
    
    try:
        opts_dict = json.loads(opts_raw)
        opts_formatted = "\n".join([f"{k}: {v}" for k, v in opts_dict.items()])
    except:
        opts_formatted = opts_raw
        
    print(f"\n[MedQA {i+1}/{num_medqa}]")
    print(f"Q: {q[:80]}...")
    print(f"Ground Truth: Option {truth_idx} ({truth_ans[:40]})")
    
    medqa_prompt = f"""You are an expert physician taking the USMLE board examination. 
Read the clinical vignette and select the single best option. 
Reply with ONLY the option letter (A, B, C, or D).

Question:
{q}

Options:
{opts_formatted}

Answer (Option Letter only):"""

    try:
        res = model.generate_content(medqa_prompt)
        pred_raw = res.text.strip().replace('.', '').replace('*', '').split()
        pred_letter = pred_raw[0].upper() if pred_raw else 'NONE'
        # keep only first char if it's A, B, C, D
        if len(pred_letter) > 1 and pred_letter[0] in ['A', 'B', 'C', 'D']:
            pred_letter = pred_letter[0]
    except Exception as e:
        pred_letter = "error"
    time.sleep(3)
    
    is_corr = (pred_letter == truth_idx)
    print(f" -> Model Prediction: Option {pred_letter} ({'CORRECT' if is_corr else 'WRONG'})")
    
    medqa_results.append({
        'question': q,
        'options': opts_raw,
        'ground_truth_idx': truth_idx,
        'ground_truth_ans': truth_ans,
        'model_pred_idx': pred_letter,
        'is_correct': is_corr
    })

medqa_res_df = pd.DataFrame(medqa_results)
medqa_acc = (medqa_res_df['is_correct'].sum() / num_medqa) * 100
medqa_res_df.to_csv('results/medqa_usmle_20samples_results.csv', index=False, encoding='utf-8')

# =====================================================================
# OVERALL SUMMARY REPORT
# =====================================================================
summary_text = f"""=====================================================================
            DUAL-DATASET BENCHMARK EVALUATION SUMMARY
=====================================================================
Model Evaluated: Google Gemini Flash Lite (models/gemini-flash-lite-latest)

1. PubMedQA (Biomedical Research QA - 20 Samples):
   - Plain LLM Accuracy (Zero-shot, without evidence): {pqa_plain_acc:.1f}%
   - Context-Grounded Accuracy (With evidence abstract): {pqa_grounded_acc:.1f}%
   - Impact of Grounding (RAG Delta): +{pqa_grounded_acc - pqa_plain_acc:.1f}% improvement
   - Saved File: results/pubmedqa_20samples_results.csv

2. MedQA USMLE (Physician-Level Clinical vignettes - 20 Samples):
   - Board Exam Accuracy: {medqa_acc:.1f}%
   - Saved File: results/medqa_usmle_20samples_results.csv
=====================================================================
"""
print("\n" + summary_text)

with open('results/EVALUATION_SUMMARY.txt', 'w', encoding='utf-8') as f:
    f.write(summary_text)

print("All benchmark results and summary saved to 'results/' directory successfully!")

