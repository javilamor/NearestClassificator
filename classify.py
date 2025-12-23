import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import classification_report
from tqdm import tqdm

class TopicClassifier:
    def __init__(self, TopicsJsonPath="topics.json"):
        """
        Constructor: Carrega la configuració, el model i prepara els centroides.
        :param TopicsJsonPath: Ruta al fitxer JSON generat per build_topics.py
        """
        self.TopicsJsonPath = TopicsJsonPath
        
        # Inicialització de variables de classe
        self.Cfg = {}
        self.Model = None
        self.Dim = 0
        self.Topics = []
        self.TopicNames = []

        # Flux d'inicialització
        self._LoadConfig()
        self._LoadModel()
        self._PrepareTopics()

    # --- MÈTODES PRIVATS (INTERNAL LOGIC) ---

    @staticmethod
    def _L2Norm(X: np.ndarray) -> np.ndarray:
        """
        Normalitza vectors (Mètode estàtic auxiliar).
        Divideix cada vector per la seva magnitud per obtenir norma=1.
        """
        Den = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        return X / Den

    def _LoadConfig(self):
        """Llegeix el fitxer de configuració JSON."""
        try:
            with open(self.TopicsJsonPath, "r", encoding="utf-8") as F:
                self.Cfg = json.load(F)
        except FileNotFoundError:
            raise FileNotFoundError(f"No s'ha trobat l'arxiu {self.TopicsJsonPath}")

    def _LoadModel(self):
        """Carrega el model SentenceTransformer especificat al JSON."""
        ModelName = self.Cfg.get("model_name")
        print(f"Carregant model: {ModelName}...")
        self.Model = SentenceTransformer(ModelName)
        
        # Determinar dimensió dels embeddings
        self.Dim = self.Model.get_sentence_embedding_dimension()
        if not self.Dim:
            self.Dim = self.Cfg.get("dim", 384) # Dimensió del model paraphrase-multilingual-MiniLM-L12-v2

    def _PrepareTopics(self):
        """
        Pre-calcula la matriu de centroides per a una inferència ràpida.
        Converteix les llistes del JSON a matrius NumPy optimitzades.
        """
        self.Topics = []
        self.TopicNames = []
        
        RawTopics = self.Cfg.get("topics", [])
        print(f"Processant {len(RawTopics)} temes...")

        for T in RawTopics:
            # Recuperar els vectors prototipus (centroides) del JSON
            RawProtos = [np.array(P["vector"], dtype=np.float32) for P in T["prototypes"]]
            
            # Validar la dimensió correcta
            ValidProtos = [V for V in RawProtos if V.shape[0] == self.Dim]
            
            if not ValidProtos:
                continue

            # Crear matriu per tema
            P = np.stack(ValidProtos)
            P = self._L2Norm(P) # Normalitzacií per assegurar consistència amb Cosine Similarity
            
            # Guardar l'estructura optimitzada en memòria
            self.Topics.append({
                "name": T["name"],
                "thr": float(T.get("threshold", 0.5)),
                "protos": P
            })
            self.TopicNames.append(T["name"])
            
        print(f"Classificador llest amb {len(self.Topics)} temes actius.")

    # --- MÈTODES PÚBLICS (PREDICCIO) ---

    def Predict(self, Inputs, TopK=2, BatchSize=32):
        """
        Metode universal de predicció. 
        Accepta tant un string únic com una llista de strings.
        Retorna: Llista de diccionaris amb scores i assignacions.
        """
        IsSingle = isinstance(Inputs, str)
        Sentences = [Inputs] if IsSingle else Inputs

        # 1. Encoding Vectoritzat (Batch)
        # Genera embeddings per a totes les frases d'entrada de cop
        Embeddings = self.Model.encode(
            Sentences, 
            batch_size=BatchSize, 
            convert_to_numpy=True, 
            show_progress_bar=not IsSingle
        )
        Embeddings = self._L2Norm(Embeddings)

        Results = []

        # 2. Inferencia Matricial
        for I, Emb in enumerate(Embeddings):
            # Expandir dimensio per operacions matricials (1, dim)
            Emb = Emb.reshape(1, -1)
            
            RowRes = {"assigned": [], "scores": []}
            
            for T in self.Topics:
                # Similitud Cosinus: 
                # Multiplicar el vector frase (Emb) contra la matriu de prototipus (T["protos"])
                
                SimScores = np.max(Emb @ T["protos"].T)
                ScoreVal = float(SimScores)
                
                # Guardar Score informatiu
                RowRes["scores"].append({"topic": T["name"], "score": round(ScoreVal, 4)})
                
                # Decisió basada en Threshold (Llindar)
                if ScoreVal >= T["thr"]:
                    RowRes["assigned"].append((T["name"], ScoreVal))
            
            # Ordenar resultats per puntuació descendent
            RowRes["assigned"].sort(key=lambda x: x[1], reverse=True)
            RowRes["scores"].sort(key=lambda x: x["score"], reverse=True)
            
            # Retallar resultats segons TopK demanat
            RowRes["scores"] = RowRes["scores"][:TopK]
            RowRes["assigned"] = RowRes["assigned"][:TopK]
            
            Results.append(RowRes)

        return Results[0] if IsSingle else Results

    def Evaluate(self, Df: pd.DataFrame, TextCol="text", LabelCol="labels"):
        """
        Avalua el model contra un DataFrame de Test i mostra el Classification Report.
        :param Df: DataFrame amb les dades de test.
        :param TextCol: Nom de la columna amb el text.
        :param LabelCol: Nom de la columna amb les etiquetes reals (list).
        """
        print(f"\n Avaluant dataset ({len(Df)} files)...")
        
        # Obtenir prediccions massives
        dfTestPanda = Df.to_pandas()
        Texts = dfTestPanda[TextCol].tolist()
        Predictions = self.Predict(Texts, TopK=2, BatchSize=64)
        
        # Preparar vectors per a Sklearn (Classification Report)
        YTrue = []
        YPred = []
        
        Label2Id = {Name: I for I, Name in enumerate(self.TopicNames)}
        NumClasses = len(self.TopicNames)

        for I, Row in tqdm(dfTestPanda.iterrows(), total=len(dfTestPanda), desc="Generant mètriques"):
            # A. Realitat
            GtVec = np.zeros(NumClasses, dtype=int)
            RealLabels = Row[LabelCol].tolist() if isinstance(Row[LabelCol], np.ndarray) else (
                Row[LabelCol] if isinstance(Row[LabelCol], list) else []
            )
            
            for Lab in RealLabels:
                if Lab in Label2Id:
                    GtVec[Label2Id[Lab]] = 1
            YTrue.append(GtVec)
            
            # B. Predicció del model
            PredVec = np.zeros(NumClasses, dtype=int)
            # Extreure només el nom del tema de la llista de tuples [('XXXX', 0.9), ...]
            PredLabels = [P[0] for P in Predictions[I]["assigned"]]
            
            for Lab in PredLabels:
                if Lab in Label2Id:
                    PredVec[Label2Id[Lab]] = 1
            YPred.append(PredVec)

        print("\n" + "="*60)
        print("RESULTATS DE L'AVALUACIÓ")
        print("="*60)
        
        # Generar l'informe estadístic (Precision, Recall, F1)
        print(classification_report(
            np.array(YTrue), 
            np.array(YPred), 
            target_names=self.TopicNames, 
            zero_division=0
        ))