import eel
import os
import re
import unicodedata
from nrclex import NRCLex
from deep_translator import GoogleTranslator
from typing import Dict, List
from functools import lru_cache

_translator_instance = GoogleTranslator(source='auto', target='en')

@lru_cache(maxsize=1024)
def _traducir_texto_global(texto: str) -> str:
    try:
        return _translator_instance.translate(texto)
    except Exception:
        return texto

class DetectorEtapasDuelo:
    def es_texto_relevante(self, texto: str) -> bool:
        texto_normalizado = self.normalizar_texto(texto)
        total_palabras_clave = 0
        etapas_coincidencias = set()
        for etapa, regex_list in self._palabras_regex.items():
            for rx in regex_list:
                if rx.search(texto_normalizado):
                    total_palabras_clave += 1
                    etapas_coincidencias.add(etapa)
                    if total_palabras_clave >= 2 or len(etapas_coincidencias) >= 1:
                        return True
        return False

    def __init__(self):
        self._patrones_compilados = {}
        self._palabras_regex = {}
        self.mapeo_emociones_duelo = {
            'negacion': {
                'emociones_clave': ['surprise', 'anticipation'],
                'sentimientos_clave': ['positive'],
                'palabras_indicativas': [
                    'no', 'imposible', 'mentira', 'error', 'equivocado', 'sueno', 'pesadilla',
                    'creer', 'real', 'verdad', 'negar', 'rechazar', 'falso', 'inventado',
                    'fantasia', 'ilusion', 'irrelevante', 'temporal', 'pasajero', 'confusion',
                    'malentendido', 'engano', 'broma', 'absurdo', 'ridiculo', 'imposibilidad',
                    'increible', 'negativa', 'resistir', 'evitar', 'ignorar', 'bloquear',
                    'ocultar', 'esto no puede ser', 'no puede ser real', 'esto no paso',
                    'esto no es verdad', 'sigo sonando', 'no ha pasado', 'no lo acepto'
                ],
                'patrones': [
                    r'\bno puede ser\b', r'\besto no es real\b', r'\besto no paso\b', r'\bno acepto\b',
                    r'\bno es cierto\b', r'\bmentira\b', r'\bestoy soñando\b', r'\bno lo creo\b',
                    r'\besto no ha pasado\b', r'\besto no es verdad\b'
                ]
            },
            'ira': {
                'emociones_clave': ['anger', 'disgust'],
                'sentimientos_clave': ['negative'],
                'palabras_indicativas': [
                    'furioso', 'enojado', 'rabia', 'culpa', 'injusto', 'odio', 'maldito',
                    'porque', 'cruel', 'destino', 'molesto', 'irritado', 'indignado', 'enfadado',
                    'colerico', 'iracundo', 'resentimiento', 'amargura', 'hostilidad', 'desprecio',
                    'rencor', 'venganza', 'castigar', 'culpable', 'responsable', 'culpar',
                    'traicion', 'abandono', 'injusticia', 'abuso', 'maltrato', 'horrible',
                    'terrible', 'espantoso', 'detestable', 'repugnante', 'insoportable', 'blasfemia',
                    'me enfurece', 'me indigna', 'me enoja', 'no es justo'
                ],
                'patrones': [
                    r'\bpor qu[eé]\b', r'\bno es justo\b', r'\bme da rabia\b', r'\bestoy furioso\b',
                    r'\bpor su culpa\b', r'\bme enoja\b', r'\bme enfurece\b', r'\besto es injusto\b',
                    r'\bquiero vengar\b', r'\bculpa (es|de)\b'
                ]
            },
            'negociacion': {
                'emociones_clave': ['anticipation', 'fear'],
                'sentimientos_clave': ['negative'],
                'palabras_indicativas': [
                    'si', 'hubiera', 'ojala', 'prometo', 'intercambio', 'dios', 'tiempo',
                    'volver', 'cambiar', 'hacer', 'quisiera', 'desearia', 'esperanza', 'posibilidad',
                    'oportunidad', 'segundo', 'chance', 'intentar', 'probar', 'esfuerzo', 'luchar',
                    'negociar', 'pacto', 'acuerdo', 'trato', 'condicion', 'sacrificio', 'ofrecer',
                    'daria todo', 'todo por ti', 'milagro', 'senal', 'cura', 'sanacion', 'ruego',
                    'por favor', 'suplica', 'si tan solo', 'dar todo', 'una oportunidad', 'otra oportunidad'
                ],
                'patrones': [
                    r'\bsi hubiera\b', r'\bsi pudiera\b', r'\bojal[áa]\b', r'\bsi tan solo\b',
                    r'\buna oportunidad\b', r'\bhago todo\b', r'\bdaria todo\b', r'\bpor favor\b',
                    r'\bruego que\b', r'\bcambio todo\b'
                ]
            },
            'depresion': {
                'emociones_clave': ['sadness', 'fear'],
                'sentimientos_clave': ['negative'],
                'palabras_indicativas': [
                    'triste', 'vacio', 'solo', 'sin esperanza', 'dolor', 'llorar', 'perdido',
                    'oscuridad', 'profundo', 'nada', 'desesperado', 'derrotado', 'abatido',
                    'roto', 'quebrado', 'lagrimas', 'lamento', 'llanto', 'sollozar', 'melancolia',
                    'nostalgia', 'pena', 'congoja', 'agotado', 'exhausto', 'sin fuerzas',
                    'sin sentido', 'inutil', 'gris', 'vacío profundo', 'abismo', 'hoyo', 'pozo',
                    '¿para qué?', 'deprimido', 'sin ganas', 'apatico', 'desolado', 'desaliento',
                    'no me importa', 'sin motivo'
                ],
                'patrones': [
                    r'\bno puedo\b', r'\bya no\b', r'\bno importa\b', r'\bme siento roto\b',
                    r'\bestoy roto\b', r'\bno tengo fuerzas\b', r'\bno puedo mas\b', r'\bpara qu[eé]\b',
                    r'\bnada tiene sentido\b', r'\bme quiero rendir\b'
                ]
            },
            'aceptacion': {
                'emociones_clave': ['trust', 'joy'],
                'sentimientos_clave': ['positive'],
                'palabras_indicativas': [
                    'acepto', 'entiendo', 'paz', 'tranquilo', 'seguir', 'aprender', 'recordar',
                    'honrar', 'memoria', 'adelante', 'aceptar', 'aceptacion', 'comprendo',
                    'serenidad', 'calma', 'continuar', 'avanzar', 'progresar', 'crecer',
                    'gratitud', 'esperanza', 'futuro', 'sanacion', 'recuperacion', 'liberado',
                    'descanso', 'sanado', 'curacion', 'renacer', 'vida nueva', 'acepto que',
                    'hoy estoy bien', 'mejorar', 'rehacer', 'adaptarme', 'construir', 'en paz',
                    'ser responsable', 'dar sentido', 'rendir homenaje'
                ],
                'patrones': [
                    r'\bhe aprendido\b', r'\bseguir adelante\b', r'\bestoy en paz\b', r'\bhe aceptado\b',
                    r'\bestoy agradecido\b', r'\bme siento en paz\b', r'\bhe encontrado\b', r'\bme ha enseñado\b',
                    r'\bpuedo vivir\b', r'\bmejoro cada dia\b'
                ]
            }
        }
        self.explicacion_etapas = {
            'negacion': 'La negación es una reacción inicial que implica dificultad para aceptar la pérdida, actuando como un mecanismo de defensa temporal.',
            'ira': 'La ira aparece como una respuesta de frustración y enojo ante la situación que no se puede controlar.',
            'negociacion': 'En la negociación se intenta buscar alternativas o promesas para revertir la pérdida o aliviar el dolor.',
            'depresion': 'La depresión se caracteriza por sentimientos profundos de tristeza, vacío y desesperanza.',
            'aceptacion': 'La aceptación implica la comprensión y la adaptación a la nueva realidad, permitiendo seguir adelante.'
        }
        self.recomendaciones_etapas = {
            'negacion': ["Permítete sentir y aceptar tus emociones poco a poco.","Habla con personas de confianza sobre lo que estás pasando.","Evita aislarte; la compañía ayuda a procesar la pérdida.","Mantén una rutina diaria para dar estructura a tu día.","Consulta con un profesional si te sientes bloqueado."],
            'ira': ["Practica ejercicios de respiración para calmar la mente.","Haz actividad física para liberar tensiones.","Expresa tu enojo con creatividad (arte, escritura).","Evita tomar decisiones importantes en momentos de ira.","Busca apoyo emocional para manejar la frustración."],
            'negociacion': ["Reconoce que no todo está bajo tu control.","Escribe tus pensamientos para entender mejor tus emociones.","Establece metas pequeñas y alcanzables.","Acepta que algunas pérdidas son irreversibles.","Busca ayuda profesional para trabajar el duelo."],
            'depresion': ["No te aísles; mantén contacto con amigos o familiares.","Realiza actividades que antes disfrutabas, aunque no tengas ganas.","Considera la terapia psicológica o grupos de apoyo.","Cuida tu alimentación y descanso.","Sé paciente contigo mismo; el proceso lleva tiempo."],
            'aceptacion': ["Continúa cuidando tu bienestar emocional.","Practica la gratitud diariamente.","Mantén relaciones saludables y apoyo social.","Involúcrate en actividades que te aporten sentido.","Comparte tu experiencia para ayudar a otros."]
        }
        self._compilar_patrones()
        self.palabras_negacion = {'no', 'nunca', 'jamás', 'jamas', 'tampoco', 'ninguno', 'ninguna', 'nada', 'nadie', 'sin', 'falta', 'carece', 'ausente'}
        self.translator = _translator_instance

    def _compilar_patrones(self):
        for etapa, config in self.mapeo_emociones_duelo.items():
            patrones_compilados = []
            for patron in config.get('patrones', []):
                try:
                    patrones_compilados.append(re.compile(self.normalizar_texto(patron), re.IGNORECASE))
                except re.error:
                    patrones_compilados.append(re.compile(re.escape(self.normalizar_texto(patron)), re.IGNORECASE))
            self._patrones_compilados[etapa] = patrones_compilados
            palabras_regex = []
            for palabra in config.get('palabras_indicativas', []):
                palabra_norm = self.normalizar_texto(palabra)
                if palabra_norm:
                    try:
                        if ' ' in palabra_norm:
                            palabras_regex.append(re.compile(re.escape(palabra_norm), re.IGNORECASE))
                        else:
                            palabras_regex.append(re.compile(r'\b' + re.escape(palabra_norm) + r'\b', re.IGNORECASE))
                    except re.error:
                        palabras_regex.append(re.compile(re.escape(palabra_norm), re.IGNORECASE))
            self._palabras_regex[etapa] = palabras_regex

    def normalizar_texto(self, texto: str) -> str:
        texto = '' if texto is None else str(texto)
        texto_normalizado = unicodedata.normalize('NFKD', texto)
        texto_sin_acentos = ''.join([c for c in texto_normalizado if not unicodedata.combining(c)])
        return texto_sin_acentos.lower().strip()

    def traducir_texto_cached(self, texto: str) -> str:
        texto_key = '' if texto is None else str(texto).strip()
        if not texto_key:
            return ""
        try:
            return _traducir_texto_global(texto_key)
        except Exception:
            return texto_key

    def analizar_emociones(self, texto: str) -> Dict:
        try:
            texto_ingles = self.traducir_texto_cached(texto)
        except Exception:
            texto_ingles = texto or ""
        try:
            emotion = NRCLex(texto_ingles)
            return {'emociones': emotion.affect_frequencies, 'emociones_raw': emotion.affect_dict, 'palabras_emocionales': emotion.affect_list}
        except Exception:
            return {'emociones': {}, 'emociones_raw': {}, 'palabras_emocionales': []}

    def detectar_negacion_contextual(self, texto_normalizado: str, palabra_objetivo: str) -> bool:
        if not palabra_objetivo:
            return False
        tokens = re.findall(r'\w+', texto_normalizado)
        target_tokens = re.findall(r'\w+', palabra_objetivo.lower())
        if not target_tokens:
            return False
        for i in range(len(tokens) - len(target_tokens) + 1):
            if tokens[i:i+len(target_tokens)] == target_tokens:
                start = max(0, i-5)
                end = min(len(tokens), i + len(target_tokens) + 2)
                window = tokens[start:end]
                for w in window:
                    if w in self.palabras_negacion:
                        window_str = " ".join(window)
                        if re.search(r'\bno\b.*\bno\b', window_str):
                            return False
                        return True
        return False

    def calcular_puntuacion_etapa(self, texto: str, analisis_emociones: Dict, etapa: str) -> float:
        config_etapa = self.mapeo_emociones_duelo[etapa]
        puntuacion = 0.0
        texto_normalizado = self.normalizar_texto(texto)
        for emocion in config_etapa.get('emociones_clave', []):
            valor_emocion = analisis_emociones.get('emociones', {}).get(emocion, 0)
            puntuacion += float(valor_emocion) * 3.0
        for sentimiento in config_etapa.get('sentimientos_clave', []):
            valor_sentimiento = analisis_emociones.get('emociones', {}).get(sentimiento, 0)
            puntuacion += float(valor_sentimiento) * 1.5
        for rx in self._palabras_regex.get(etapa, []):
            m = rx.search(texto_normalizado)
            if m:
                matched_text = m.group(0)
                if self.detectar_negacion_contextual(texto_normalizado, matched_text):
                    puntuacion -= 1.5
                else:
                    puntuacion += 1.0
        for rx_p in self._patrones_compilados.get(etapa, []):
            if rx_p.search(texto_normalizado):
                puntuacion += 2.0
        if puntuacion < 0:
            puntuacion = 0.0
        return puntuacion

    def normalizar_puntuaciones(self, puntuaciones: Dict[str, float]) -> Dict[str, float]:
        total = sum(puntuaciones.values())
        if total == 0:
            return {etapa: 1.0/len(puntuaciones) for etapa in puntuaciones.keys()}
        return {etapa: puntuacion / total for etapa, puntuacion in puntuaciones.items()}

    def analizar_respuestas_individuales(self, respuestas: List[str]) -> Dict:
        puntuaciones_por_respuesta = {}
        for i, respuesta in enumerate(respuestas):
            respuesta_str = str(respuesta).strip()
            if not respuesta_str:
                continue
            analisis = self.analizar_emociones(respuesta_str)
            puntuaciones = {}
            for etapa in self.mapeo_emociones_duelo.keys():
                puntuaciones[etapa] = self.calcular_puntuacion_etapa(respuesta_str, analisis, etapa)
            puntuaciones_por_respuesta[f'respuesta_{i+1}'] = puntuaciones
        return puntuaciones_por_respuesta

    def detectar_etapa_duelo(self, texto_usuario) -> Dict:
        if isinstance(texto_usuario, list):
            respuestas = [str(r).strip() for r in texto_usuario if str(r).strip()]
            texto_completo = " ".join(respuestas)
        else:
            respuestas = [str(texto_usuario).strip()] if str(texto_usuario).strip() else []
            texto_completo = str(texto_usuario).strip()
        if not texto_completo:
            return {'error': True, 'mensaje': 'No se proporcionó texto para analizar'}
        if not self.es_texto_relevante(texto_completo):
            return {
            'error': True,
            'mensaje': 'El texto ingresado no parece estar relacionado con un proceso de duelo. Por favor, responde con más detalle sobre tus emociones o vivencias personales.'
        }
        analisis_completo = self.analizar_emociones(texto_completo)
        puntuaciones_finales = {etapa: 0.0 for etapa in self.mapeo_emociones_duelo.keys()}
        for etapa in self.mapeo_emociones_duelo.keys():
            puntuaciones_finales[etapa] = self.calcular_puntuacion_etapa(texto_completo, analisis_completo, etapa)
        puntuaciones_individuales = self.analizar_respuestas_individuales(respuestas)
        for respuesta_data in puntuaciones_individuales.values():
            for etapa, puntuacion in respuesta_data.items():
                puntuaciones_finales[etapa] += puntuacion
        puntuaciones_normalizadas = self.normalizar_puntuaciones(puntuaciones_finales)
        etapa_principal = max(puntuaciones_normalizadas, key=puntuaciones_normalizadas.get)
        confianza_principal = puntuaciones_normalizadas[etapa_principal]
        etapa_sugerida = etapa_principal
        etapas_secundarias = []
        if confianza_principal < 0.4:
            etapas_ordenadas = sorted(puntuaciones_normalizadas.items(), key=lambda x: x[1], reverse=True)
            etapas_secundarias = [e for e, _ in etapas_ordenadas[1:3]]
        recomendaciones = self.recomendaciones_etapas.get(etapa_sugerida.split('-')[0], [])
        recomendacion_html = "<ul>"
        for consejo in recomendaciones:
            recomendacion_html += f"<li>{consejo}</li>"
        recomendacion_html += "</ul>"
        return {
            'etapa_sugerida': etapa_sugerida,
            'confianza': round(confianza_principal * 100, 2),
            'descripcion': self.explicacion_etapas[etapa_sugerida.split('-')[0]],
            'explicacion': self.explicacion_etapas[etapa_sugerida.split('-')[0]],
            'recomendacion': recomendacion_html,
            'puntuaciones_todas': {k: round(v * 100, 2) for k, v in puntuaciones_normalizadas.items()},
            'puntuaciones_raw': {k: round(v, 2) for k, v in puntuaciones_finales.items()},
            'analisis_emocional': analisis_completo.get('emociones', {}),
            'palabras_emocionales': analisis_completo.get('palabras_emocionales', []),
            'etapas_secundarias': etapas_secundarias,
            'texto_analizado': texto_completo[:200] + "..." if len(texto_completo) > 200 else texto_completo
        }

detector = DetectorEtapasDuelo()

@eel.expose
def detectar_etapa(respuestas):
    try:
        resultado = detector.detectar_etapa_duelo(respuestas)
        return resultado
    except Exception as e:
        print(f"Error en detectar_etapa: {e}")
        return {"error": True, "mensaje": f"Error interno: {str(e)}"}

if __name__ == "__main__":
    carpeta_web = os.path.dirname(os.path.abspath(__file__))
    eel.init(carpeta_web)
    opciones = {'mode': 'default', 'host': 'localhost', 'port': 8000, 'size': (900, 700)}
    try:
        eel.start('sentimientos.html', **opciones)
    except Exception as e:
        print(f"Error al iniciar: {e}")
        eel.start('sentimientos.html', mode=None, host='localhost', port=8000)