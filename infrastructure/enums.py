from enum import Enum
import infrastructure.constants
import os

class Languages(Enum):
    DEFAULT=0
    CATALA=1
    CASTELLA=2
    ANGLES=3

class Mappers():

    @staticmethod
    def FromLanguageEnum(select):
        if select=="1":
            return (infrastructure.constants.catalantestDatasetPath, infrastructure.constants.catalanTopics,infrastructure.constants.catalanApiModelPath, infrastructure.constants.catalantestDatasetPath, infrastructure.constants.catalanModel)
        if select=="2":
            return (infrastructure.constants.spanishtestDatasetPath, infrastructure.constants.spanishTopics,infrastructure.constants.spanishApiModelPath, infrastructure.constants.spanishtestDatasetPath, infrastructure.constants.spanishModel)
        return Languages.DEFAULT
    
    @staticmethod
    def FromLanguagePathFile(select):
        
        if select=="1":
            return infrastructure.constants.catalanSentences
        if select=="2":
            return infrastructure.constants.spanishSentences
       
        return infrastructure.constants.defaultSentences