from flask import Flask, request, render_template
import fitz  # PyMuPDF
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import uuid
import os

app = Flask(__name__)
chroma_client = chromadb.Client(Settings(anonymized_telemetry=False))
collection = chroma_client.create_collection(name="pdf_chunks")
model = SentenceTransformer("all-MiniLM-L6-v2")

def extract_text_chunks(pdf_path, chunk_size=500):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    return chunks

@app.route("/", methods=["GET", "POST"])
def index():
    response = ""
    if request.method == "POST":
        if "pdf" in request.files:
            pdf = request.files["pdf"]
            pdf_path = os.path.join("uploads", pdf.filename)
            os.makedirs("uploads", exist_ok=True)
            pdf.save(pdf_path)
            chunks = extract_text_chunks(pdf_path)
            for chunk in chunks:
                embedding = model.encode(chunk).tolist()
                collection.add(documents=[chunk], embeddings=[embedding], ids=[str(uuid.uuid4())])
            response = "PDF carregado e indexado com sucesso!"
        elif "question" in request.form:
            question = request.form["question"]
            question_embedding = model.encode(question).tolist()
            results = collection.query(query_embeddings=[question_embedding], n_results=3)
            response = "Resposta baseada nos documentos:<br><br>" + "<br><br>".join(results["documents"][0])
    return render_template("index.html", response=response)

if __name__ == "__main__":
    app.run(debug=True)
