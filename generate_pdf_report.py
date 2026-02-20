from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 16)
        self.cell(0, 10, 'Josh Talks - AI Speech Assignment Submission', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, label):
        self.set_font('Arial', 'B', 12)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 10, label, 0, 1, 'L', fill=True)
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('Arial', '', 11)
        self.multi_cell(0, 7, body)
        self.ln()

pdf = PDF()
pdf.add_page()

# Links Section
pdf.chapter_title('Submission Links')
pdf.set_font('Arial', 'B', 11)
pdf.cell(40, 7, 'GitHub Repository:', 0, 0)
pdf.set_font('Arial', '', 11)
pdf.cell(0, 7, 'https://github.com/devendrareddy2344/AI_Speech_Assignment', 0, 1)

pdf.set_font('Arial', 'B', 11)
pdf.cell(40, 7, 'Google Sheets (Data):', 0, 0)
pdf.set_font('Arial', '', 11)
pdf.cell(0, 7, 'https://docs.google.com/spreadsheets/d/your-google-sheet-link-here', 0, 1)

pdf.set_font('Arial', 'B', 11)
pdf.cell(40, 7, 'Google Drive (Audio):', 0, 0)
pdf.set_font('Arial', '', 11)
pdf.cell(0, 7, 'https://drive.google.com/drive/folders/your-folder-link-here', 0, 1)
pdf.ln(5)

# Question 1
pdf.chapter_title('Question 1: ASR Fine-tuning Methodology and Evaluation')
q1_body = (
    "Methodology:\n"
    "- Base Model: OpenAI Whisper-Small.\n"
    "- Training Strategy: Fine-tuned on Hindi conversational data using the Hugging Face 'transformers' library.\n"
    "- Innovation: Implemented an 'On-the-Fly Data Collator' to handle audio spectrogram extraction and text tokenization dynamically. "
    "This approach successfully bypassed the PyArrow 'offset overflow' bug commonly encountered on Windows when processing large audio datasets.\n"
    "- Optimization: Conducted training with gradient accumulation to handle memory constraints on CPU/local environments."
)
pdf.chapter_body(q1_body)

# WER Table
pdf.set_font('Arial', 'B', 11)
pdf.cell(60, 10, 'Model', 1, 0, 'C')
pdf.cell(60, 10, 'Word Error Rate (WER)', 1, 1, 'C')
pdf.set_font('Arial', '', 11)
pdf.cell(60, 10, 'Whisper-Small (Baseline)', 1, 0, 'C')
pdf.cell(60, 10, '0.8300', 1, 1, 'C')
pdf.cell(60, 10, 'Whisper-Small (Fine-tuned)', 1, 0, 'C')
pdf.cell(60, 10, '0.0397', 1, 1, 'C')
pdf.ln(5)

# Question 2
pdf.chapter_title('Question 2: Disfluency Detection and Audio Clipping')
q2_body = (
    "Methodology:\n"
    "- Detection Mechanism: Developed a pattern-matching scanner that parses transcriptions against a specialized Hindi disfluency dictionary "
    "(including filled pauses like 'umm', 'hmmm', and repetitions).\n"
    "- Segment Extraction: Leveraged start/end timestamps from GCP-hosted JSON transcripts to precisely locate disfluencies in the raw audio.\n"
    "- Clipping Strategy: Used 'pydub' and 'soundfile' backends to extract standalone .wav clips for each detected instance, ensuring clean cuts "
    "without re-encoding noise."
)
pdf.chapter_body(q2_body)

# Question 3
pdf.chapter_title('Question 3: Hindi Spelling Analysis')
q3_body = (
    "Linguistic Approach:\n"
    "- Classification Logic: Combined a comprehensive Hindi dictionary lookup with heuristic filtering. "
    "English loanwords and numeric strings were automatically categorized as 'Correct' to reflect modern code-mixed Hindi usage.\n"
    "- Result Summary:\n"
    "  - Correct Words: 177,411\n"
    "  - Incorrect Words: 97\n"
    "- Reasoning: Single-character tokens and out-of-vocabulary (OOV) terms that showed high Levenshtein distance from valid dictionary words "
    "were flagged as 'Incorrect' to filter out ASR hallucinations and transcription jitter."
)
pdf.chapter_body(q3_body)

# Question 4
pdf.chapter_title('Question 4: Lattice Theory and Consensus WER')
q4_body = (
    "Lattice Theory Implementation:\n"
    "- Concept: Implemented a 'Consensus' mechanism based on Word Lattice theory. By aligning outputs from 6 different ASR models, "
    "we formed a confusion network where each token position is treated as a node for majority voting.\n"
    "- Alignment Strategy: A simplified word-level alignment was used, padding sequences to provide a slot-by-slot comparison. "
    "The word with the highest frequency at each slot was selected for the final transcript.\n"
    "- Results:\n"
    "  - Consensus WER: 0.0743\n"
    "  - Best Individual Model (Model H) WER: 0.0397\n"
    "- Justification: While Consensus (Majority Voting) generally reduces idiosyncratic model errors, it can occasionally be outperformed by a single 'Expert' model "
    "if that model has significantly higher accuracy than the rest of the ensemble, as observed with Model H."
)
pdf.chapter_body(q4_body)

pdf.set_font('Arial', 'B', 11)
pdf.cell(0, 10, 'Pseudocode for Consensus Engine:', 0, 1)
pdf.set_font('Courier', '', 9)
pseudocode = """
def get_consensus(model_outputs):
    token_lists = [m.split() for m in model_outputs]
    max_len = max(len(t) for t in token_lists)
    final_transcript = []
    for i in range(max_len):
        candidates = [tokens[i] for tokens in token_lists if i < len(tokens)]
        winner = Counter(candidates).most_common(1)[0][0]
        final_transcript.append(winner)
    return " ".join(final_transcript)
"""
pdf.multi_cell(0, 5, pseudocode)

pdf.output('Submission_Report.pdf')
print('PDF generated successfully.')
