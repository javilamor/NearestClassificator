import os

# Constants
trainedModePath = "/home/jordiavila/tfm/trained-model/"
catalantestDatasetPath = "/home/jordiavila/tfm/trained-model/catalan/"
spanishtestDatasetPath = "/home/jordiavila/tfm/trained-model/spanish/"
outputModelPath = "/home/jordiavila/tfm/output-model/"
FinalModelPath = "/home/jordiavila/tfm/el-meu-model-final/"
catalanOneClassificationSentences = "/home/jordiavila/tfm/bert/src/files/FrasesSintetiquesUnaClassificacio.tsv"
catalanTwoClassificationSentences = "/home/jordiavila/tfm/bert/src/files/FrasesSintetiquesCatalaDobleClassificacio.tsv"
catalanSentences = "/home/jordiavila/tfm/synthetic-data/Synthetic Data/ResultApi/catalan/SenseRepetits.tsv"
spanishSentences = "/home/jordiavila/tfm/synthetic-data/Synthetic Data/ResultApi/spanish/SinRepetidos.tsv"
catalanTopics = "/home/jordiavila/tfm/synthetic-data/Synthetic Data/ResultApi/catalan/catalanTopics.json"
spanishTopics = "/home/jordiavila/tfm/synthetic-data/Synthetic Data/ResultApi/spanish/spanishTopics.json"
catalanApiModelPath = "/home/jordiavila/tfm/api/api/src/topics/catalan/catalanTopics.json"
spanishApiModelPath = "/home/jordiavila/tfm/api/api/src/topics/spanish/spanishTopics.json"
catalanModel = "projecte-aina/ST-NLI-ca_paraphrase-multilingual-mpnet-base"
spanishModel = "hiiamsid/sentence_similarity_spanish_es"
defaultSentences = catalanOneClassificationSentences