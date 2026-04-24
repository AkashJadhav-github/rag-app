from fastapi import FastAPI, UploadFile
import shutil
from rag import create_qa_chain

app = FastAPI()

qa_chain = None

@app.post("/upload")
async def upload_file(file: UploadFile):
    global qa_chain

    file_path = f"./{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    qa_chain = create_qa_chain(file_path)

    return {"message": "File processed successfully"}

@app.get("/ask")
def ask_question(q: str):
    global qa_chain

    if not qa_chain:
        return {"error": "Upload a document first"}

    result = qa_chain.invoke({"query": q})

    return {
        "answer": result["result"],
        "sources": [doc.page_content[:200] for doc in result["source_documents"]]
    }