import requests
import time


class check():
    @staticmethod
    def check_connection():
        # Aquesta és la URL directa al fitxer de configuració del model al Hub
        url_config = "https://huggingface.co/projecte-aina/bert-base-cased-ca-v2/raw/main/config.json"

        print(f"Intentant connectar amb: {url_config}")
        print("Això pot trigar uns segons...")

        try:
            # Temps límit de 10 segons per si la connexió es queda penjada
            response = requests.get(url_config, timeout=10)
            
            # Comprovem si la resposta del servidor és un èxit (codi 200)
            if response.status_code == 200:
                print("\n" + "="*30)
                print("✅ ÈXIT DE CONNEXIÓ!")
                print("S'ha pogut descarregar el fitxer de configuració.")
                print("Això vol dir que la teva connexió a Hugging Face funciona.")
                print("El problema podria ser una altra cosa (potser una versió antiga de 'transformers'?).")
                # Mostrem un tros del que ha descarregat
                print("\nContingut (parcial):")
                print(response.text[:150] + "...")
                print("="*30)
                
            else:
                # Ha rebut una resposta, però no és la correcta (ex: 404 No trobat)
                print(f"\n❌ ERROR DE RESPOSTA")
                print(f"La connexió s'ha fet, però el servidor ha respost amb un error: {response.status_code}")
                print("Això és estrany, ja que la URL és correcta.")

        except requests.exceptions.ConnectionError as e:
            # Aquest és l'error més probable si no hi ha connexió
            print(f"\n" + "="*30)
            print(f"❌ ERROR DE CONNEXIÓ (ConnectionError)")
            print("Python no s'ha pogut connectar a Hugging Face.")
            print("Això confirma que el problema és la teva xarxa.")
            print("\n--- Solucions Immediates ---")
            print("1. Revisa que tinguis Internet.")
            print("2. Desactiva qualsevol VPN que estiguis utilitzant.")
            print("3. Revisa el teu Firewall (de Windows, macOS o antivirus). Pot estar bloquejant Python.")
            print("4. Si estàs a una xarxa d'empresa/universitat, és molt probable que el seu firewall estigui bloquejant l'accés.")
            print("="*30)
            # print(f"\nDetall de l'error: {e}") # Descomenta si vols veure l'error complet

        except requests.exceptions.Timeout:
            # S'ha trigat massa
            print(f"\n❌ ERROR: TEMPS ESGOTAT (Timeout)")
            print("La connexió ha trigat més de 10 segons i s'ha tallat.")
            print("Això indica una connexió a Internet molt lenta o inestable.")

        except Exception as e:
            # Qualsevol altre error
            print(f"\n❌ HA FALLAT AMB UN ALTRE ERROR:")
            print(e)