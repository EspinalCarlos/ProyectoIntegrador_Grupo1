import logging

from backend.services.ud6_cnn import run_ud6_cnn

from backend.services.inference import (
    run_ud7_transfer,
    run_ud7_lora,
    run_ud8_vae,
    run_ud9_seq,
    cargar_modelo_rul
)

from backend.services.fusion import fusion_tardia

from backend.validators import (
    validar_archivo,
    validar_imagen,
    validar_csv,
    validar_modelos
)


logger = logging.getLogger(__name__)


class RNAPBackendService:

    def __init__(
        self,
        w_visual=0.55,
        w_seq=0.45
    ):

        self.w_visual = w_visual
        self.w_seq = w_seq

    # REGISTRO DE ERRORES

    def registrar_error(self, nombre, error, errores):

        errores[nombre] = {
            "tipo": type(error).__name__,
            "mensaje": str(error)
        }

        logger.warning(
            "Error en %s: %s",
            nombre,
            str(error)
        )

    # EJECUCION SEGURA DE MODELOS

    def ejecutar_modelo(
        self,
        nombre,
        funcion,
        errores,
        *args,
        **kwargs
    ):

        try:

            resultado = funcion(*args, **kwargs)

            if not isinstance(resultado, dict):

                raise RuntimeError(
                    "El modelo devolvio un resultado invalido."
                )

            if resultado.get("estado") != "OK":

                raise RuntimeError(
                    resultado.get(
                        "mensaje",
                        "El modelo no completo la prediccion."
                    )
                )

            return resultado

        except Exception as error:

            self.registrar_error(
                nombre,
                error,
                errores
            )

            return None

    # ORQUESTADOR PRINCIPAL

    def predict_multimodal(
        self,
        image_tensor=None,
        seq_window=None,
        motor=None,
        normalizado=True,
        modelo_visual="transfer",
        modelo_secuencial="rnn"
    ):

        errores = {}

        # VALIDACION DE ENTRADAS

        if image_tensor is None and seq_window is None:

            raise ValueError(
                "Debe proporcionar una imagen "
                "o un archivo CSV."
            )

        validar_modelos(
            modelo_visual,
            modelo_secuencial
        )

        if image_tensor is not None:

            validar_imagen(image_tensor)

        checkpoint = None

        if seq_window is not None:

            ruta = validar_archivo(seq_window)

            if ruta.suffix.lower() != ".csv":

                raise ValueError(
                    "El archivo debe tener extension CSV."
                )

            arquitecturas = [modelo_secuencial]

            arquitecturas += [
                nombre
                for nombre in ["rnn", "lstm", "gru"]
                if nombre != modelo_secuencial
            ]

            # BUSCAR UN CHECKPOINT DISPONIBLE
            # PARA VALIDAR LOS DATOS SECUENCIALES

            for arquitectura in arquitecturas:

                try:

                    _, checkpoint = cargar_modelo_rul(
                        arquitectura
                    )

                    break

                except Exception as error:

                    self.registrar_error(
                        arquitectura,
                        error,
                        errores
                    )

            if checkpoint is not None:

                motor = validar_csv(
                    archivo_csv=seq_window,
                    features=checkpoint["features"],
                    ventana=checkpoint["window"],
                    motor=motor
                )

        # INICIALIZACION DE RESULTADOS

        r6 = None
        r7_transfer = None
        r7_lora = None
        r8 = None

        r9 = {}

        resultado_visual = None
        resultado_secuencial = None

        # UD6, UD7 Y UD8 - VISION ARTIFICIAL

        if image_tensor is not None:

            r6 = self.ejecutar_modelo(
                "cnn",
                run_ud6_cnn,
                errores,
                image_tensor
            )

            r7_transfer = self.ejecutar_modelo(
                "transfer",
                run_ud7_transfer,
                errores,
                image_tensor
            )

            r7_lora = self.ejecutar_modelo(
                "lora",
                run_ud7_lora,
                errores,
                image_tensor
            )

            r8 = self.ejecutar_modelo(
                "vae",
                run_ud8_vae,
                errores,
                image_tensor
            )

            if modelo_visual == "lora":

                resultado_visual = r7_lora

            else:

                resultado_visual = r7_transfer

        # UD9 - MODELOS SECUENCIALES

        if seq_window is not None and checkpoint is not None:

            for arquitectura in ["rnn", "lstm", "gru"]:

                if arquitectura in errores:

                    continue

                resultado = self.ejecutar_modelo(
                    arquitectura,
                    run_ud9_seq,
                    errores,
                    seq_window,
                    arquitectura=arquitectura,
                    motor=motor,
                    normalizado=normalizado
                )

                if resultado is not None:

                    r9[arquitectura] = resultado

            resultado_secuencial = r9.get(
                modelo_secuencial
            )

        # CONTABILIZAR MODELOS EXITOSOS

        resultados_visuales = {
            "cnn": r6,
            "transfer": r7_transfer,
            "lora": r7_lora,
            "vae": r8
        }

        modelos_exitosos = [
            nombre
            for nombre, resultado
            in resultados_visuales.items()
            if resultado is not None
        ]

        modelos_exitosos.extend(r9.keys())

        modelos_solicitados = (
            (4 if image_tensor is not None else 0)
            + (3 if seq_window is not None else 0)
        )

        if not modelos_exitosos:

            raise RuntimeError(
                "Ningun modelo pudo completar el diagnostico. "
                f"Errores: {errores}"
            )

        # FUSION TARDIA

        fusion = fusion_tardia(
            resultado_visual,
            resultado_secuencial,
            w_visual=self.w_visual,
            w_seq=self.w_seq
        )

        if (
            image_tensor is not None
            and seq_window is not None
            and fusion["estado"] != "OK"
        ):

            fusion["motivo"] = (
                "Uno o ambos modelos seleccionados "
                "para la fusion no estan disponibles."
            )

        # ESTADO GENERAL DEL DIAGNOSTICO

        if errores:

            estado = "Parcial"

        else:

            estado = "OK"

        # RESPUESTA FINAL

        return {
            "estado": estado,

            "ud6_cnn": r6,
            "ud7_transfer": r7_transfer,
            "ud7_lora": r7_lora,
            "ud8_latent_vae": r8,
            "ud9_sequences": r9,

            "fusion_tardia": fusion,

            "resumen_ejecucion": {
                "modelos_solicitados": modelos_solicitados,
                "modelos_exitosos": len(modelos_exitosos),
                "modelos_fallidos": len(errores),
                "modelos_disponibles": modelos_exitosos
            },

            "errores": errores
        }