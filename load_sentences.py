import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from pathlib import Path
import infrastructure.constants as ct
import csv
import os

class Sentences:
    def __init__(self, PathFile: str):
        """
        Constructor de la classe.
        :param PathFile: Ruta (string) on es troba el fitxer de dades.
        """
        self.Path = PathFile
        self.Df = None

    def GetDatasetTestFromDisk(self):
        """
        Carrega el Dataset de test des del disc fent servir la llibreria `datasets`.
        """
        path = Path(self.Path)
        if not path.exists():
            raise Exception("El Dataset no existeix al disc.")
        
        self.dataset = DatasetDict.load_from_disk(self.Path)
        if self.dataset is None or 'test' not in self.dataset:
            raise Exception("El Dataset carregat no conté la partició 'test'.")
        
        self.DfTrainBeforeSplit = self.dataset["train"]
        splits = self.dataset["train"].train_test_split(test_size=0.1, seed=42)
        self.DfTrain = splits["train"]
        self.DfEval  = splits["test"]  
        self.DfTest  = self.dataset["test"]

    def GetWholeDataset(self):
        return self.dataset
    
    def GetDatasetTrain(self):
        return self.DfTrain
    
    def GetDatasetEval(self):
        return self.DfEval
    
    def GetDatasetWholeTrain(self):
        return self.DfTrainBeforeSplit

    def LoadDades(self):
        """
        Llegeix un fitxer TSV i el converteix en un DataFrame de pandas.
        Processa les etiquetes (strings) i les converteix en llistes.
        """
        print(f"Carregant dades des de: {self.Path}...")
        
        # Validació: Comprovar si el fitxer existeix abans d'intentar llegir
        if not os.path.exists(self.Path):
            raise FileNotFoundError(f"Error: El fitxer {self.Path} no existeix.")

        try:
            # 1. Càrrega del CSV/TSV
            # sep='\t': El fitxer està separat per tabuladors
            # header=None: No hi ha capçaleres al fitxer original
            # names=['sentence', 'label_str']:
            
            self.Df = pd.read_csv(
                self.Path, 
                sep='\t', 
                header=None, 
                names=['sentence', 'label_str'],
                quoting=csv.QUOTE_NONE 
            )
            
            print(f"S'han trobat {len(self.Df)} línies inicials.")
            print("Transformació d'etiquetes completada correctament.")
        
        except Exception as e:
            print(f"Ha sorgit un error inesperat carregant les dades: {e}")
            self.Df = None

    def GetDfTrain(self):
        """
        Retorna el DataFrame processat.
        """
        return self.DfTrain
    
    def GetDfTest(self):
        """
        Retorna el DataFrame processat.
        """
        return self.DfTest