import sys
from pathlib import Path
from typing import Tuple

# Imports locals
import load_sentences
import embedings_vizualization as viz
import manage_sentences
import build_topics as bt
from infrastructure.enums import Mappers
from infrastructure import constants
from classify import TopicClassifier


def ValidatePaths(PathLanguage: Path) -> None:
    """
    Verifica que els arxius d'entrada i els directoris de sortida existeixin.
    """
    PathLanguage = Path(PathLanguage)
    
    if not PathLanguage.exists():
        LangName = "Català" if str(PathLanguage) == constants.catalanSentences else "Español/Altres"
        raise FileNotFoundError(f"Error: No existeix l'arxiu de frases per a: {LangName} -> {PathLanguage}")

    # Crear directoris de sortida si no existeixen
    OutputPath = Path(constants.outputModelPath)
    OutputPath.mkdir(parents=True, exist_ok=True)

    TrainedModelPath = Path(constants.trainedModePath)
    TrainedModelPath.mkdir(parents=True, exist_ok=True)


def Predict(Paths: Tuple[Path,Path, Path, Path,str]) -> None:
    """
    Executa la lògica de predicció/avaluació.
    """
    PathLanguage, PathTopics,ApiPathTopics, PathTestDataset, modelName = Paths
    
    print(f"--- Iniciant Predicció ---\nDataset Test: {PathTestDataset}\nModels: {PathTopics}")
    
    ValidatePaths(PathLanguage)

    Load = load_sentences.Sentences(str(PathLanguage))
    Load.GetDatasetTestFromDisk()
    Df = Load.GetDatasetWholeTrain()
    DfTrain = Load.GetDatasetTrain()
    DfEval = Load.GetDatasetEval()
    DfTest = Load.GetDfTest()

   
    
    # Avaluació
    Classifier = TopicClassifier(str(PathTopics))
    Classifier.Evaluate(Df=DfTest, TextCol="sentence", LabelCol="label")
    print("Predicció finalitzada.")


def Train(Paths: Tuple[Path, Path, Path,Path,str]) -> None:
    """
    Executa la lògica d'entrenament del model.
    """
    PathLanguage, PathTopics,ApiPathTopics, PathTestDataset, modelName = Paths
    
    print(f"--- Iniciant Entrenament ---\nLlenguatge: {PathLanguage}")
    
    ValidatePaths(PathLanguage)

    # 1. Càrrega de dades
    Load = load_sentences.Sentences(str(PathLanguage))
    Load.GetDatasetTestFromDisk()
    Df = Load.GetDatasetWholeTrain()
    DfTrain = Load.GetDatasetTrain()
    DfEval = Load.GetDatasetEval()

    # 2. Processament
    Manage = manage_sentences.Manage(Df,DfTrain,DfEval)
    Manage.SetLabels()

    # 3. Obtenció de datasets processats
    AllLabels = Manage.GetAllLabels()


    # 5. Construcció i entrenament del model
    BuildTopic = bt.BuildTopics(CountValidacio=0.2, PathTopic=str(PathTopics),ApiPathTopics=str(ApiPathTopics))
    BuildTopic.SetDf(Df, DfTrain=DfTrain, DfEval=DfEval)
    BuildTopic.setLabels(AllLabels)
    BuildTopic.SetModel(modelName)
    
    BuildTopic.Main()
    print("Entrenament finalitzat.")

def PrintPlot(Paths: Tuple[Path, Path, Path,Path,str]) -> None:

    PathLanguage, PathTopics,ApiPathTopics, PathTestDataset, modelName = Paths

    Load = load_sentences.Sentences(str(PathLanguage))
    Load.GetDatasetTestFromDisk()
    Df = Load.GetDatasetWholeTrain()
    DfTrain = Load.GetDatasetTrain()
    DfEval = Load.GetDatasetEval()


      # 2. Processament
    Manage = manage_sentences.Manage(Df,DfTrain,DfEval)
    Manage.SetLabels()

    # 3. Obtenció de datasets processats
    AllLabels = Manage.GetAllLabels()
    
    Viz = viz.TopicEmbeddingViz(
    ModelName=modelName,
    Method="umap",
    MaxPoints=8000,
    TopNLabels=25,
    ShowCentroids=True
    )

    Emb, Cent = Viz.Build(
    Sentences=DfTrain["sentence"],
    Labels=DfTrain["label"]
    )

    Viz.Visualize(
        Title="UMAP 2D - Train",
        SamplesPerLabel=200,
        SavePath="umap_train.png"
    )


def ChooseLanguage() -> Tuple[Path, Path, Path, str]:
    """
    Gestiona la interacció amb l'usuari per seleccionar l'idioma.
    """
    Options = {
        "1": "Català",
        "2": "Español"
    }
    
    print("\nSelecciona idioma:")
    for Key, Val in Options.items():
        print(f"{Key}. {Val}")
        
    LangSelection = input('Selecció: ').strip()
    
    try:
        Paths = Mappers.FromLanguageEnum(LangSelection)
        # Retornar com objectes Path
        return (Path(Paths[0]), Path(Paths[1]), Path(Paths[2]), Path(Paths[3]),Paths[4])
    except Exception as E:
        print(f"Error seleccionant idioma: {E}")
        sys.exit(1)


if __name__ == '__main__':

    print("\n--- Sistema NLP ---")
    print("P. Predict")
    print("T. Train")
    print("V. Visualitzar")
    # print("A. Anàlisi") 
    
    ActionSelection = input('Selecciona acció: ').strip().upper()
    print(f"Acció seleccionada: {ActionSelection}")

    try:
        if ActionSelection == "T":
            ConfigPaths = ChooseLanguage()
            Train(ConfigPaths)
            
        elif ActionSelection == "P":
            ConfigPaths = ChooseLanguage()
            Predict(ConfigPaths)
            
        elif ActionSelection == "V":
            ConfigPaths = ChooseLanguage()
            PrintPlot(ConfigPaths)
            
        else:
            print("Opció no vàlida.")
            
    except Exception as E:
        print(f"\nS'ha produït un error inesperat: {E}")