from sklearn.model_selection import train_test_split
import pandas as pd
import infrastructure.constants as ct
from ast import literal_eval
import re 

class Manage:
    def __init__(self, DfWholeTrain, DfTrain,DfEval):
                
        # Inicialitzar variables globals de la classe
        self.Labels = []
        self.AllLabels = set()
        self.Df = DfWholeTrain
        self.DfTrain =DfTrain
        self.DfEval = DfEval

    def FormatBasicLabels(self):
        """
        Transforma la columna 'label_str' (text amb separadors) 
        en una llista real de Python a la columna 'label'.
        """
        if self.Df is None:
            raise Exception("There is no dataframe loaded. Try load one before call me")
        
        print("\n---- Some labels... ----")
        
        # Convertir string "A|B" -> llista ['A', 'B']
        # Mantenir 'label' i 'label_str' en minúscula, Important!!! ojo
        self.Df['label'] = self.Df['label_str'].apply(
            lambda x: [Label.strip() for Label in x.split('|')] if isinstance(x, str) else []
        )
        print(self.Df.head())
    
    def SetLabels(self):
        """
        Recorrer totes les files per trobar totes les etiquetes úniques possibles al dataset.
        """
        if self.Df is None:
            raise Exception("There is no dataframe loaded. Try load one before call me")
        
        self.AllLabels = set()
        for LlistaEtiquetes in self.Df['label']:
            self.AllLabels.update(LlistaEtiquetes)
        
        self.Labels = sorted(list(self.AllLabels))

    
    def GetAllLabels(self):
        return self.Labels        
        
    def GetDF(self):
        return self.Df
    
    def SetDF(self, Df):
        self.Df = Df

    def SplitData(self):
        """
        Realitza una divisió manual estratificada per a Multi-Label.
        Assegura que almenys un exemple de cada etiqueta vagi al Train.
        """
        if self.Df is None:
            raise Exception("There is no dataframe loaded. Try load one before call me")
        
        # etiquetes calculades
        if not hasattr(self, 'Labels') or not self.Labels:
            self.SetLabels()

        print("Iniciant Split estratificat manual per Multi-Label...")

        # 1. IDENTIFICAR "LLAVORS" (SEEDS)
        # Assegurar que com a mínim 1 exemple de cada etiqueta va al Train
        TrainIndices = set()
        
        # Iterar per cada etiqueta única que existeix
        for Label in self.Labels:
            # Buscar files que continguin aquesta etiqueta
            Matches = self.Df[self.Df['label'].apply(lambda x: Label in x)].index
            
            if len(Matches) > 0:
                # Afegir el primer cas trobat al conjunt d'índexs d'entrenament segurs
                TrainIndices.add(Matches[0])
        
        print(f"Assegurades {len(TrainIndices)} files (una per cada etiqueta única) al Train.")

        # 2. SEPARAR LA RESTA
        # Indexs del dataframe
        AllIndices = set(self.Df.index)
        
        # Els que sobren-> dividir aleatòriament
        RemainingIndices = list(AllIndices - TrainIndices)
        
        # 3. SPLIT DE LA RESTA
        IdxTrainRest, IdxTest = train_test_split(
            RemainingIndices, 
            test_size=0.2, 
            random_state=42
        )
        
        # 4. Join
        FinalTrainIndices = list(TrainIndices) + IdxTrainRest
        FinalTestIndices = IdxTest

        # 5. Crear els DF finalts
        DfTrain = self.Df.loc[FinalTrainIndices]
        DfTest = self.Df.loc[FinalTestIndices]

        print(f" -> Mida Train Final: {len(DfTrain)}")
        print(f" -> Mida Test Final: {len(DfTest)}")

        # Preparar X i y 
        self.X_train = DfTrain.drop(['label', 'label_str'], axis=1, errors='ignore') 
        self.y_train = DfTrain['label']
        self.X_test = DfTest.drop(['label', 'label_str'], axis=1, errors='ignore')
        self.y_test = DfTest['label']
        
        # Verificar que totes les etiquetes estan al DF final
        self.__CheckLabelsInTrain()

        # Crear el subconjunt d'avaluació des del train
        TrainSubset, EvalSubset = train_test_split(
            DfTrain, 
            test_size=0.1, 
            random_state=42
        )
        
        self.DfTrain = TrainSubset
        self.DfEval = EvalSubset
        self.DfTest = DfTest

    def GetDfTrain(self):
        return self.DfTrain

    def GetDfEval(self):
        return self.DfEval

    def GetDfTest(self):
        return self.DfTest
    
    def SaveDatasetTest(self, DfTest, DatasetPath):
        """Guardar el dataset de test a disc."""
        DfTest.to_csv(DatasetPath)
    
    def GetDatasetTest(self, DatasetPath):
        """Carrega el dataset de test des de disc."""
        self.DfTest = pd.read_csv(DatasetPath)
        return self.DfTest
    
    def FormatLabels(self):
        """Parsejar les etiquetes del test si venen com strings."""
        self.DfTest['label'] = self.DfTest['label'].apply(self.ParseList)

    def ParseList(self, X):
        """Convertir string representation of list "[a, b]" a llista real."""
        if isinstance(X, list): return X
        if isinstance(X, str) and X.startswith("["):
            try:
                return literal_eval(X)
            except:
                return []
        return []

    def __CheckLabelsInTrain(self):
        """
        Funció auxiliar privada per validar que estan totes les etiquetes al train.
        """
        EtiquetesTrain = set()
        for Llista in self.y_train:
            EtiquetesTrain.update(Llista)
            
        Missing = set(self.Labels) - EtiquetesTrain
        
        if len(Missing) == 0:
            print("OK, Totes les etiquetes estan presents al conjunt d'entrenament.")
        else:
            print(f"Ojo! Falten aquestes etiquetes al train: {Missing}")

    # --- Preprocessament ---
    
    def preprocessSentences(self):
        """Executa la pipeline de neteja de text."""
        self.__MinusSentence()
        self.__OnlyStrSentence()
        self.__CleanWebCharacters()

    def __MinusSentence(self):
        """Passa a minúscules."""
        self.Df['sentence'] = self.Df['sentence'].str.lower()

    def __OnlyStrSentence(self):
        """Assegura que tot són strings."""
        self.Df['sentence'] = self.Df['sentence'].apply(lambda x: x if isinstance(x, str) else "")
       
    def __CleanWebCharacters(self):
        """Elimina URLs, tags HTML i espais extra."""
        NoURL = r'https?://\S+'
        self.Df['sentence'] = self.Df['sentence'].str.replace(NoURL, '', regex=True)
        
        NoHttp = r'<.*?>'
        self.Df['sentence'] = self.Df['sentence'].str.replace(NoHttp, '', regex=True)
        
        NoManyBackSpace = r'\s+'
        self.Df['sentence'] = self.Df['sentence'].str.replace(NoManyBackSpace, ' ', regex=True)

    def ShowProportionClassification(self):
        """Mostra estadístiques de les etiquetes."""
        print(self.Df.head())
        LabelsExplotades = self.Df['label'].explode()
        RecompteLabels = LabelsExplotades.value_counts()
        print("--- Recompte d'etiquetes ---")
        print(RecompteLabels)
        
        # Calcular la distribució (percentatge)
        DistribucioLabels = LabelsExplotades.value_counts(normalize=True)

        print("\n--- Distribució (Percentatge) ---")
        print(DistribucioLabels * 100)
        
    def SaveClassification(self):
        """Guarda les estadístiques a un fitxer txt."""
        LabelsExplotades = self.Df['label'].explode()
        LabelsExplotades.value_counts().to_csv(
            "classficicacions_individuals.txt",
            sep='\t',
            encoding='utf-8'
        )