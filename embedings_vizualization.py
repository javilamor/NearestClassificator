import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from sentence_transformers import SentenceTransformer
import umap
from sklearn.decomposition import PCA

class TopicEmbeddingViz:
    def __init__(
        self,
        ModelName,
        Method="umap", # "umap" o "pca"
        BatchSize=256,
        MaxPoints=8000,
        RandomState=42,
        # UMAP params
        Metric="cosine",
        Neighbors=15,
        MinDist=0.1,
        ShowCentroids=True,
        TopNLabels=None         
    ):
        self.ModelName = ModelName
        self.Method = (Method or "umap").lower()
        self.BatchSize = int(BatchSize)
        self.MaxPoints = int(MaxPoints)
        self.RandomState = int(RandomState)

        self.Metric = Metric
        self.Neighbors = int(Neighbors)
        self.MinDist = float(MinDist)

        self.ShowCentroids = bool(ShowCentroids)
        self.TopNLabels = TopNLabels

        self.Model = SentenceTransformer(ModelName)

        # Resultats
        self.Embeddings = None      
        self.Centroids = None       
        self.PrimaryLabels = None   
        self.AllLabels = None       
        self.LabelValues = None

    # ---------- Utils ----------
    def L2Norm(self, X):
        Den = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        return X / Den

    def SplitLabels(self, LabelValue):
        # "A | B" -> ["A","B"] ; ["A","B"] -> ["A","B"]
        if isinstance(LabelValue, str):
            Parts = [x.strip() for x in LabelValue.split("|") if x.strip()]
            return Parts or ["SENSE_LABEL"]
        if isinstance(LabelValue, (list, tuple)):
            Parts = [str(x).strip() for x in LabelValue if str(x).strip()]
            return Parts or ["SENSE_LABEL"]
        return ["SENSE_LABEL"]

    def PrimaryLabel(self, LabelValue):
        Parts = self.SplitLabels(LabelValue)
        return Parts[0] if Parts else "SENSE_LABEL"

    def ApplyTopN(self, Labels):
        if self.TopNLabels is None:
            return Labels
        Values, Counts = np.unique(np.array(Labels), return_counts=True)
        Keep = set(Values[np.argsort(-Counts)][: self.TopNLabels].tolist())
        return [Lab if Lab in Keep else "ALTRES" for Lab in Labels]
    
    def SetModel(self, ModelNameStr):
        self.ModelName = ModelNameStr 

    # ---------- Core: embeddings + centroides ----------
    def Build(self, Sentences, Labels):
        """
        Sentences: llista/seq de frases
        Labels: llista/seq de labels per frase (str "A | B" o list)
        """
        Sentences = list(Sentences)
        Labels = list(Labels)
        self.LabelValues = Labels

        # 1) Embeddings (totes les frases)
        X = self.Model.encode(
            Sentences,
            batch_size=self.BatchSize,
            convert_to_numpy=True,
            show_progress_bar=True
        ).astype(np.float32)

        X = self.L2Norm(X).astype(np.float32)
        self.Embeddings = X

        # 2) Labels
        Primary = [self.PrimaryLabel(L) for L in Labels]
        self.PrimaryLabels = Primary

        AllLabsSet = set()
        for L in Labels:
            for Lab in self.SplitLabels(L):
                AllLabsSet.add(Lab)
        self.AllLabels = sorted(AllLabsSet)

        # 3) Centroides per label (multi-label)
        D = X.shape[1]
        SumVec = defaultdict(lambda: np.zeros(D, dtype=np.float32))
        Count = defaultdict(int)

        for i, L in enumerate(Labels):
            Labs = self.SplitLabels(L)
            for Lab in Labs:
                SumVec[Lab] += X[i]
                Count[Lab] += 1

        Centroids = {}
        for Lab in self.AllLabels:
            C = Count.get(Lab, 0)
            if C == 0:
                Centroids[Lab] = np.zeros((D,), dtype=np.float32)
                continue
            Cent = (SumVec[Lab] / C).reshape(1, -1)
            Cent = self.L2Norm(Cent)[0].astype(np.float32)
            Centroids[Lab] = Cent

        self.Centroids = Centroids
        return self.Embeddings, self.Centroids

    # ---------- Reducció 2D ----------
    def Reduce2D(self, X):
        if self.Method == "pca":
            return PCA(n_components=2, random_state=self.RandomState).fit_transform(X)

        if self.Method == "umap":
            return umap.UMAP(
                n_components=2,
                n_neighbors=self.Neighbors,
                min_dist=self.MinDist,
                metric=self.Metric,
                random_state=self.RandomState
            ).fit_transform(X)

        raise ValueError("Method ha de ser 'pca' o 'umap'")

    def GetTargetLabels(self):
        # Si TopNLabels és None -> totes les labels detectades
        # si TopNLabels No Nono -> top N per freqüència
        if self.TopNLabels is None:
            return list(self.AllLabels)

        Values, Counts = np.unique(np.array(self.PrimaryLabels), return_counts=True)
        Order = np.argsort(-Counts)
        return Values[Order][: self.TopNLabels].tolist()


    def BalancedSampleIndices(self, PerLabel=200, UseContains=True):
        """
        Retorna:
        Idx (np.array) -> índexs seleccionats
        AssignedLabels (list[str]) -> etiqueta assignada a cada punt (per color)
        CountByLabel (dict) -> quantes mostres s'han pogut agafar per classe
        """
        if self.LabelValues is None:
            raise Exception("Primer crida Build(Sentences, Labels).")

        TargetLabels = self.GetTargetLabels()
        Rng = np.random.default_rng(self.RandomState)

        Selected = []
        SelectedSet = set()
        Assigned = {}
        CountByLabel = {}

        for Lab in TargetLabels:
            # índexs candidats per aquesta classe
            if UseContains:
                Candidates = [i for i, L in enumerate(self.LabelValues) if Lab in self.SplitLabels(L)]
            else:
                Candidates = [i for i, L in enumerate(self.LabelValues) if self.PrimaryLabel(L) == Lab]

            if len(Candidates) == 0:
                CountByLabel[Lab] = 0
                continue

            Candidates = np.array(Candidates, dtype=np.int64)
            Rng.shuffle(Candidates)

            Taken = 0
            for i in Candidates:
                if i in SelectedSet:
                    continue
                Selected.append(int(i))
                SelectedSet.add(int(i))
                Assigned[int(i)] = Lab
                Taken += 1
                if Taken >= PerLabel:
                    break

            CountByLabel[Lab] = Taken

        Idx = np.array(Selected, dtype=np.int64)
        AssignedLabels = [Assigned[i] for i in Idx]
        return Idx, AssignedLabels, CountByLabel


    # ---------- Visualització ----------
    def Visualize(self, Title="Embeddings 2D", SavePath=None, SamplesPerLabel=None, UseContains=True):
        if self.Embeddings is None or self.PrimaryLabels is None:
            raise Exception("Primer crida Build(Sentences, Labels).")

        X = self.Embeddings

        # --- Sampling ---
        if SamplesPerLabel is not None:
            Idx, Lv, CountByLabel = self.BalancedSampleIndices(PerLabel=SamplesPerLabel, UseContains=UseContains)
            Xv = X[Idx]

            print("Mostres per classe (selecció):")
            for k in sorted(CountByLabel.keys()):
                print(f"  {k}: {CountByLabel[k]}")
        else:
            Labels = self.ApplyTopN(self.PrimaryLabels)
            N = X.shape[0]
            Idx = np.arange(N)
            if N > self.MaxPoints:
                Rng = np.random.default_rng(self.RandomState)
                Idx = Rng.choice(Idx, size=self.MaxPoints, replace=False)

            Xv = X[Idx]
            Lv = [Labels[i] for i in Idx]

        # centroides només de les classes que es pinten
        PlottedSet = set(Lv)
        if "ALTRES" in PlottedSet:
            PlottedSet.remove("ALTRES")

        Centroids2D = None
        if self.ShowCentroids and self.Centroids:
            LabsCent = [Lab for Lab in self.Centroids.keys() if Lab in PlottedSet]
            if len(LabsCent) > 0:
                C = np.vstack([self.Centroids[k] for k in LabsCent]).astype(np.float32)

                XStack = np.vstack([Xv, C]).astype(np.float32)
                ZStack = self.Reduce2D(XStack)

                Z = ZStack[:Xv.shape[0]]
                Zc = ZStack[Xv.shape[0]:]
                Centroids2D = {LabsCent[i]: Zc[i] for i in range(len(LabsCent))}
            else:
                Z = self.Reduce2D(Xv)
        else:
            Z = self.Reduce2D(Xv)

        # Plot (centroid)
        LabsArr = np.array(Lv)
        Uniq = np.unique(LabsArr)

        plt.figure(figsize=(12, 8))
        for Lab in Uniq:
            M = LabsArr == Lab
            plt.scatter(Z[M, 0], Z[M, 1], s=8, alpha=0.6, label=Lab)

        if Centroids2D:
            Cx = [Centroids2D[k][0] for k in Centroids2D.keys()]
            Cy = [Centroids2D[k][1] for k in Centroids2D.keys()]
            plt.scatter(Cx, Cy, s=40, c="black", marker="o", label="Centroids", zorder=5)
            for K in Centroids2D.keys():
                plt.text(Centroids2D[K][0], Centroids2D[K][1], K, fontsize=7)

        plt.title(Title)
        plt.xlabel("Dim 1")
        plt.ylabel("Dim 2")
        plt.legend(markerscale=2, bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()

        if SavePath:
            plt.savefig(SavePath, dpi=200)
        plt.show()
