import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sentence_transformers import SentenceTransformer
from collections import defaultdict

# Constants globals
DevSize = 0.10   # percentatge per validació
RandomSeed = 42

class BuildTopics():
    def __init__(self, CountValidacio, PathTopic: str, ApiPathTopics:str):
        self.CountValidacio = CountValidacio
        self.PathTopic = PathTopic
        self.ApiPathTopics = ApiPathTopics
        
        # Inicialitzem variables a None
        self.Df = None
        self.DfTrain = None
        self.DfEval = None
        self.ModelName = ""
        self.Model = None
        self.AllLabels = []

    def L2Norm(self, X: np.ndarray) -> np.ndarray:
        """
        Normalitza els vectors fila perquè tinguin norma L2 = 1.
        'Similitud del Cosinus' paper: https://arxiv.org/abs/1908.10084 
        """
        Den = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        return X / Den

    def BinarizeLabels(self, LabelLists, AllLabels):
        """
        Convertir llistes d'etiquetes en una matriu binària (One-Hot / Multi-Hot Encoding).
        Ex: ['A', 'C'] -> [1, 0, 1, 0...]
        """
        Lab2Idx = {Lab: i for i, Lab in enumerate(AllLabels)}
        Y = np.zeros((len(LabelLists), len(AllLabels)), dtype=np.int8)
        
        for R, Labs in enumerate(LabelLists):
            for Lab in Labs:
                if Lab in Lab2Idx:
                    Y[R, Lab2Idx[Lab]] = 1
        return Y, Lab2Idx

    def SweepThreshold(self, YTrue, Scores, Grid=None):
        """
        Trobar el llindar òptim que maximitza l'F1-Score.
        Multi-label, buscar a partir de quina similitud 
        es considera que la frase pertany al tema.
        """
        if Grid is None:
            # TEst valors entre 0.20 i 0.70
            Grid = np.linspace(0.20, 0.70, 51)
            
        BestT, BestF1 = 0.50, -1.0
        
        for T in Grid:
            # Predicció: 1 si l'score supera T, 0 si no
            YPred = (Scores >= T).astype(int)
            F1 = f1_score(YTrue, YPred, zero_division=0)
            
            if F1 > BestF1:
                BestF1, BestT = F1, float(T)
                
        return BestT, BestF1

    def SetDf(self, Df, DfTrain, DfEval):
        self.DfTrain = DfTrain
        self.DfEval = DfEval

    def SetModel(self, ModelNameStr):
        # 1. Guardar el nom del model
        self.ModelName = ModelNameStr 
        
        # 2. Carregar l'objecte per fer els càlculs d'embeddings
        print(f"Carregant model Transformer: {ModelNameStr} ...")
        self.Model = SentenceTransformer(ModelNameStr)

    def setLabels(self, AllLabels):
        self.AllLabels = AllLabels

    def Main(self):
        """
        Funció principal:
        1. Calcula embeddings del conjunt d'entrenament.
        2. Calcula el Centroide de cada tema.
        3. Calibra els llindars de decisió.
        4. Guarda el model lleuger (JSON) a disc.
        """
        print(f"Temes detectats ({len(self.AllLabels)}): {self.AllLabels}")

        # 'sentence' és la columna del DataFrame
        DevTexts = self.DfTrain["sentence"]
        
        print("Generant embeddings per al conjunt de validació (Train)...")
        # Generara vectors i normalitzarr
        DevEmb = self.L2Norm(self.Model.encode(
            DevTexts, 
            batch_size=256, 
            convert_to_numpy=True, 
            show_progress_bar=True
        ))
        
        # Convertir les etiquetes de text a matriu binària
        YDev, Lab2Idx = self.BinarizeLabels(self.DfTrain["label"], self.AllLabels)

        # Guardar els Centroides
        TopicVectors = {}
        
        print("Calculant centroides per a cada tema...")
        sentences = self.DfTrain["sentence"]
        labels = self.DfTrain["label"]

        # 1) Encode tots els textos 1 cop
        X = self.L2Norm(self.Model.encode(
            sentences,
            batch_size=256,
            convert_to_numpy=True,
            show_progress_bar=True
        )).astype(np.float32)   # (N, D)

        D = X.shape[1]
        sum_vec = defaultdict(lambda: np.zeros(D, dtype=np.float32))
        count   = defaultdict(int)

        # 2) Agrega sumes i comptadors
        for i, L in enumerate(labels):
            if isinstance(L, str):
                L = [x.strip() for x in L.split("|")]
            for lab in L:
                sum_vec[lab] += X[i]
                count[lab] += 1

        # 3) Centroides (mitjana + normalització)
        TopicVectors = {}
        for Lab in self.AllLabels:
            c = count.get(Lab, 0)
            if c == 0:
                print(f"Tema sense positius al train: {Lab}")
                TopicVectors[Lab] = np.zeros((D,), dtype=np.float32)
                continue

            centroid = (sum_vec[Lab] / c).reshape(1, -1)
            centroid = self.L2Norm(centroid)[0].astype(np.float32)
            TopicVectors[Lab] = centroid

        # Calibratge 
        Thresholds = {}
        F1PerTopic = {}
        
        print("Optimitzant llindars (Threshold Sweep)...")
        for Lab in self.AllLabels:
            Idx = Lab2Idx[Lab]
            Centroid = TopicVectors[Lab]
            
            # Si el centroid és buit o incorrecte, jump!!
            if Centroid.ndim == 0 or Centroid.size < 10:
                Thresholds[Lab] = 1.0 # Llindar màxim
                F1PerTopic[Lab] = 0.0
                continue
            
            # Càlcul de similitud: Producte escalar
            Scores = DevEmb @ Centroid 
            
            # Buscar el millor
            Thr, F1 = self.SweepThreshold(YDev[:, Idx], Scores)
            Thresholds[Lab] = Thr
            F1PerTopic[Lab] = float(F1)

        # Rendiment
        MacroF1 = float(np.mean(list(F1PerTopic.values())))
        print(f"F1 mitjà per tema (Estimació en Train/Dev): {MacroF1:.3f}")

        # Guarfa fitxer
        # 'topics', 'prototypes', 'vector'
        Artifacts = {
            "created_utc": int(time.time()),
            "taxonomy_version": "topics_v1",
            "model_name": self.ModelName,
            "dim": int(next(iter(TopicVectors.values())).shape[0]) if TopicVectors else 384,
            "topics": []
        }
        
        for Lab in self.AllLabels:
            Centroid = TopicVectors[Lab]
            Artifacts["topics"].append({
                "name": Lab,
                "threshold": float(Thresholds[Lab]),
                "prototypes": [
                    {"vector": Centroid.tolist(), "note": "centroide global"}
                ],
                "dev_f1": F1PerTopic[Lab]
            })

        Path(self.PathTopic).write_text(
            json.dumps(Artifacts, ensure_ascii=False, indent=2), 
            encoding="utf-8"
        )

        Path(self.ApiPathTopics).write_text(
            json.dumps(Artifacts, ensure_ascii=False, indent=2), 
            encoding="utf-8"
        )
        print("Guardat model JSON a: " + self.PathTopic)