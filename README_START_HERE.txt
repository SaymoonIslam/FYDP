========================================================================================
                      FINAL YEAR DESIGN PROJECT (FYDP) MASTER REPOSITORY
========================================================================================
Project Group: 262-038 | Department of Computer Science & Engineering, UIU
Project Title: BioClaim-RAG / BioHeal-RAG: Fine-Grained Claim Verification, Self-Correction, 
               and Risk-Calibrated Abstention for Biomedical Question Answering
Supervisor: Sadia Islam, Lecturer, Dept. of CSE

এই ফোল্ডারে আমাদের প্রজেক্টের সব চূড়ান্ত ও প্রয়োজনীয় ফাইল একদম সুশৃঙ্খলভাবে সাজিয়ে রাখা হয়েছে।
টিম মেম্বার এবং ফ্যাকাল্টির সাথে শেয়ার করার জন্য এটিই আমাদের একমাত্র অফিশিয়াল মাস্টার ফোল্ডার।

--- ফোল্ডার ও ফাইল নেভিগেশন গাইড ---

1. [Documentation_and_Reports/] (পিডিএফ রিপোর্টসমূহ)
   ├── BioClaim_Group_Master_Handbook.pdf
   │   -> টিম মেম্বারদের পুরো প্রজেক্ট সহজে বোঝানো এবং ফ্যাকাল্টির ভাইবা প্রস্তুতির ৪-পৃষ্ঠার হ্যান্ডবুক।
   │
   ├── BioClaim_Bangla_Research_Gap_Report.pdf
   │   -> আন্তর্জাতিক গবেষণা পেপারের স্ট্যান্ডার্ডে লিটারেচার রিভিউ, গ্যাপ অ্যানালাইসিস ও সিস্টেম আর্কিটেকচার রিপোর্ট।
   │
   └── Original_Semester1_Proposal_Report.pdf
       -> আমাদের ১ম সেমিস্টারের মূল ইনিশিয়াল প্রপোজাল রিপোর্ট।

2. [DATASETS/] (১৭৫,০০০+ ক্লিন সায়েন্টিফিক ও মেডিকেল স্যাম্পল)
   ├── 1_PubMedQA/          -> ১,০০০টি পাবমেড অ্যাবস্ট্রাক্ট ভিত্তিক গবেষণা প্রশ্ন ও গ্রাউন্ড ট্রুথ।
   ├── 2_SciFact/           -> ১,১০৯টি সায়েন্টিফিক ক্লেইম ও ৫,১৮৩টি পেপারের এভিডেন্স লাইব্রেরি।
   ├── 3_MedQuAD/           -> ১৬,৪০৭টি NIH ও CDC-এর বাস্তব পেশেন্ট ও ক্লিনিক্যাল প্রশ্ন।
   ├── 4_MedQA_USMLE/       -> ১,২৭৩টি আমেরিকান মেডিকেল বোর্ড পরীক্ষার ডায়াগনস্টিক প্রশ্ন।
   ├── 5_Clinical_NLI4CT/   -> ১৫৫,৭৫৪টি ক্লিনিক্যাল ট্রায়াল এভিডেন্স ও ড্রাগ সেফটি পেয়ার্স।
   └── MASTER_DATASET_SUMMARY.txt -> সব ডেটাসেটের অফিশিয়াল স্ট্যাটিস্টিকস বিবরণী।

3. [Baseline_Experiments_and_Results/] (মডেল টেস্টিং, কোড ও রেজাল্ট)
   ├── BioClaim_Baseline_ML_Experiment.ipynb
   │   -> গুগল কোলাব (Google Colab) নোটবুক। কোলাবে ওপেন করে সেল-বাই-সেল রান করে ফ্যাকাল্টিকে দেখানো যাবে।
   │
   ├── run_ml_baseline_experiment.py
   │   -> Data Professor স্টাইলের ক্লাসিক্যাল ML মডেল (Random Forest, Logistic Regression, Naive Bayes) কোড।
   │
   ├── run_dual_benchmark.py
   │   -> PubMedQA এবং MedQA USMLE-এর ওপর এলএলএম (Gemini Flash Lite) বেঞ্চমার্কিং স্ক্রিপ্ট।
   │
   ├── plots/
   │   -> model_comparison_barchart.png (অ্যাকুরেসির রঙিন বার-চার্ট) এবং কনফিউশন ম্যাট্রিক্স হিটম্যাপ।
   │
   └── csv_results/
       -> baseline_ml_comparison_table.csv, EVALUATION_SUMMARY.txt এবং স্যাম্পল টেস্ট রেজাল্ট টেবিল।

========================================================================================
