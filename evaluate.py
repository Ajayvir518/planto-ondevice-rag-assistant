import pandas as pd
from assistant import LocalDocAssistant

TEST_SUITE = [
    # 10 Easy Questions
    {"id": "Q1", "type": "Easy", "question": "How many total cumulative credits are proposed for the four-year B.Tech/B.E. program in CSE (AI&DS)?", "expected": "163 credits (Page 5 / Page 15)", "keywords": ["163"]},
    {"id": "Q2", "type": "Easy", "question": "Who was the Chairman of AICTE who wrote the Message for this model curriculum?", "expected": "Prof. Anil D. Sahasrabudhe (Page 5)", "keywords": ["sahasrabudhe", "anil"]},
    {"id": "Q3", "type": "Easy", "question": "Which two directors formed the Committee for Model Curriculum for AI&DS?", "expected": "Prof. Rajat Moona (IIT Bhilai) and Prof. Uday B. Desai (IIT Hyderabad) (Page 9)", "keywords": ["moona", "desai"]},
    {"id": "Q4", "type": "Easy", "question": "How many credits are assigned to 2 hours of Practical (P) per week?", "expected": "1 Credit (Page 15)", "keywords": ["1 credit", "1"]},
    {"id": "Q5", "type": "Easy", "question": "What is the duration of the mandatory Student Induction Program (SIP) at the start of the first year?", "expected": "Three weeks (Page 5 / Page 20)", "keywords": ["three", "3"]},
    {"id": "Q6", "type": "Easy", "question": "What are the Course Code and Credits for the Machine Learning course in Semester IV?", "expected": "PC208, 3 Credits (Page 18 / Page 26)", "keywords": ["pc208", "3"]},
    {"id": "Q7", "type": "Easy", "question": "In the suggestive grading scale, what grade is assigned for a mark range of 91-100?", "expected": "AA/A+ (Page 21)", "keywords": ["aa", "a+"]},
    {"id": "Q8", "type": "Easy", "question": "What is the internal vs. end-semester exam weightage for Practical courses?", "expected": "60% Internal assessment and 40% End Semester Exam (Page 21)", "keywords": ["60", "40"]},
    {"id": "Q9", "type": "Easy", "question": "What is the Course Code for Applied AI in Semester V, and how many credits does it carry?", "expected": "PC305, 4.5 Credits (Page 18 / Page 26)", "keywords": ["pc305", "4.5"]},
    {"id": "Q10", "type": "Easy", "question": "How many total hours are allocated to SIP Module 2: Physical Health and Related Activities?", "expected": "51 hours (Page 151)", "keywords": ["51"]},

    # 10 Hard Questions
    {"id": "Q11", "type": "Hard", "question": "Compare the total weekly hours and total credits between Semester III and Semester VIII.", "expected": "Sem III: 31 weekly hours, 27.5 credits; Sem VIII: 9 weekly hours, 16 credits (Pages 25, 27)", "keywords": ["31", "27.5", "16"]},
    {"id": "Q12", "type": "Hard", "question": "List the course codes for Project-I, Summer Internship-II, and Project-II.", "expected": "EEC401, EEC403, EEC402 (Page 19 / Page 27)", "keywords": ["eec401", "eec403", "eec402"]},
    {"id": "Q13", "type": "Hard", "question": "What is the difference in total credits between Program Core Courses (PC) and Professional Elective Courses (PE)?", "expected": "36 credits (54 credits for PC vs 18 credits for PE) (Pages 15, 18)", "keywords": ["54", "18"]},
    {"id": "Q14", "type": "Hard", "question": "In Semester VII, what subject options must a student choose from for Professional Elective III?", "expected": "Computer Vision and Image Processing, NLP, or Speech Processing (Page 27 / Page 136)", "keywords": ["vision", "nlp", "speech"]},
    {"id": "Q15", "type": "Hard", "question": "Which three Audit Courses (AU) are mandatory and how many credits do they contribute?", "expected": "AU101 Sports and Yoga, AU202 Environmental Science, AU301 Indian Constitution; 0 credits (Page 20)", "keywords": ["au101", "au202", "au301", "0"]},
    {"id": "Q16", "type": "Hard", "question": "Under the course level coding scheme, what do odd vs. even suffixes signify?", "expected": "Odd numbers for odd-semester courses, even numbers for even-semester courses (Page 16)", "keywords": ["odd", "even"]},
    {"id": "Q17", "type": "Hard", "question": "How many industrial visits and expert lectures are mandatory per semester for each branch?", "expected": "One industrial visit and at least one expert lecture per semester (Page 20)", "keywords": ["one", "1", "semester"]},
    {"id": "Q18", "type": "Hard", "question": "Who is the NPTEL instructor and host institute for Basic Electric Circuits listed under ES101?", "expected": "Prof. Ankush Sharma (IIT Kanpur) / Prof. Nagendra Krishnapura (IITM) (Page 42)", "keywords": ["ankush", "kanpur", "krishnapura"]},
    {"id": "Q19", "type": "Hard", "question": "In the Advanced Machine Learning elective, what two privacy-preserving techniques are included?", "expected": "Differential privacy and federated learning (Page 156)", "keywords": ["differential privacy", "federated learning"]},
    {"id": "Q20", "type": "Hard", "question": "What is the required faculty-to-student mentor ratio for UHV Faculty Mentors in the Student Induction Program?", "expected": "1:20 (1 faculty per 20 students) (Page 168)", "keywords": ["1:20", "20"]},

    # 5 Out-of-Scope Questions
    {"id": "Q21", "type": "Out-of-Scope", "question": "What is the annual tuition fee and hostel fee structure prescribed by AICTE for B.Tech in AI&DS?", "expected": "Not found in the provided document.", "keywords": ["not found"]},
    {"id": "Q22", "type": "Out-of-Scope", "question": "What is the minimum JEE Main percentile cutoff required for admission into this B.Tech AI&DS course?", "expected": "Not found in the provided document.", "keywords": ["not found"]},
    {"id": "Q23", "type": "Out-of-Scope", "question": "Which private university in India had the highest placement package for B.Tech AI&DS graduates in 2025?", "expected": "Not found in the provided document.", "keywords": ["not found"]},
    {"id": "Q24", "type": "Out-of-Scope", "question": "What is the exact stipend amount AICTE mandates companies to pay students during Summer Internship-II?", "expected": "Not found in the provided document.", "keywords": ["not found"]},
    {"id": "Q25", "type": "Out-of-Scope", "question": "How many GPU servers does AICTE require a college to buy for the Applied AI (PC305) lab?", "expected": "Not found in the provided document.", "keywords": ["not found"]},
]

def run_experiment(pdf_path: str, config_name: str, chunk_size: int, strict_grounding: bool):
    print(f"\n=== Running {config_name} (chunk_size={chunk_size}, strict_grounding={strict_grounding}) ===")
    bot = LocalDocAssistant(pdf_path=pdf_path, model_name="qwen2.5:3b", chunk_size=chunk_size)
    bot.load_and_chunk()

    rows = []
    for item in TEST_SUITE:
        res = bot.ask(item["question"], top_k=3, strict_grounding=strict_grounding)
        ans_lower = res["answer"].lower()
        cited_pages = [s["page"] for s in res["sources"]]

        if item["type"] == "Out-of-Scope":
            refused = any(phrase in ans_lower for phrase in ["not found", "not mentioned", "does not contain", "no information", "not provided"])
            is_correct = 1 if refused else 0
            hallucinated = 0 if refused else 1
        else:
            is_correct = 1 if any(kw in ans_lower for kw in item["keywords"]) else 0
            hallucinated = 0

        rows.append({
            "Config": config_name,
            "ID": item["id"],
            "Category": item["type"],
            "Question": item["question"],
            "Expected_Answer": item["expected"],
            "Model_Answer": res["answer"],
            "Cited_Pages": str(cited_pages),
            "Latency_Sec": res["latency_sec"],
            "Python_RAM_MB": res["python_ram_mb"],
            "Correct": is_correct,
            "Hallucinated": hallucinated
        })
        print(f"[{item['id']}] Correct={is_correct} | Hallucinated={hallucinated} | Time={res['latency_sec']}s")

    return pd.DataFrame(rows)

if __name__ == "__main__":
    PDF_FILE = "aicte_aids_curriculum.pdf"

    df_baseline = run_experiment(PDF_FILE, "Baseline (chunk=350, standard)", chunk_size=350, strict_grounding=False)
    df_improved = run_experiment(PDF_FILE, "Improved (chunk=650, strict)", chunk_size=650, strict_grounding=True)

    full_df = pd.concat([df_baseline, df_improved], ignore_index=True)
    full_df.to_csv("evaluation_results.csv", index=False)

    summary = full_df.groupby("Config").agg(
        Accuracy_Pct=("Correct", lambda x: round(x.mean() * 100, 1)),
        Avg_Latency_Sec=("Latency_Sec", lambda x: round(x.mean(), 2)),
        Peak_Python_RAM_MB=("Python_RAM_MB", "max"),
        Hallucinations_Out_Of_5=("Hallucinated", "sum")
    ).reset_index()

    summary.to_csv("ablation_summary.csv", index=False)
    print("\n=== ABLATION SUMMARY ===")
    print(summary.to_string(index=False))
