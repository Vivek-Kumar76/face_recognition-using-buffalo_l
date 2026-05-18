from fastapi import FastAPI, UploadFile, File   
from fastapi.responses import FileResponse
import numpy as np
from numpy.linalg import norm
import cv2
import os 


from insightface.app import FaceAnalysis   

MODEL_PATH = "./models/buffalo_l"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found {MODEL_PATH}") 

app = FastAPI()


face_analyzer = FaceAnalysis(
    name='buffalo_l',
    root='.'
)

face_analyzer.prepare(
    ctx_id=-1,                                  
    det_size=(640, 640)
)


def cosine_similarity(vec1, vec2):
    similarity = np.dot(vec1, vec2) / ( norm(vec1) * norm(vec2))
    return float(similarity)                    

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/compare_faces")
async def compare_faces(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...)
):
    image1_bytes = await image1.read()
    image2_bytes = await image2.read()

    img1 = cv2.imdecode(
        np.frombuffer(image1_bytes, np.uint8),
        cv2.IMREAD_COLOR
    )
    img2 = cv2.imdecode(
        np.frombuffer(image2_bytes, np.uint8),
        cv2.IMREAD_COLOR
    )

    # Detect faces
    pic1 = face_analyzer.get(img1)            
    pic2 = face_analyzer.get(img2)            

    if len(pic1) == 0 or len(pic2) == 0:
        return {
            "error": "No face found in one or both images"
        }
    face1 = pic1[0]
    face2 = pic2[0]


    gender1 = "Male" if face1.gender == 1 else "Female"
    gender2 = "Male" if face2.gender == 1 else "Female"

    age1 = face1.age
    age2 = face2.age

    embedding1 = face1.embedding
    embedding2 = face2.embedding


    similarity = cosine_similarity(
        embedding1,
        embedding2
    )
    match_percentage = round(similarity * 100, 2)   
    is_match = similarity > 0.6
    return {
        "similarity": similarity,
        "match_percentage": match_percentage,       
        "match": is_match,
        "gender1": gender1,
        "gender2": gender2,
        "age1": age1,
        "age2": age2
    }
if __name__ == "__main__":
    import uvicorn
    uvicorn.run( "main:app",host="127.0.0.1",port=8000)