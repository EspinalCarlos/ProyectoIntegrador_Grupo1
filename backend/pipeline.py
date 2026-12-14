from backend.services.ud6_cnn import run_ud6_cnn

from backend.services.inference import (
    run_ud7_transfer,
    run_ud7_lora,
    run_ud8_vae,
    run_ud9_seq
)

from backend.services.fusion import fusion_tardia


class RNAPBackendService:

    def __init__(
        self,
        w_visual=0.55,
        w_seq=0.45
    ):

        self.w_visual = w_visual
        self.w_seq = w_seq

    def predict_multimodal(
        self,
        image_tensor=None,
        seq_window=None,
        motor=None,
        normalizado=True,
        modelo_visual="transfer",
        modelo_secuencial="rnn"
    ):

        if modelo_visual not in ["transfer", "lora"]:
            raise ValueError("Modelo visual no valido")

        if modelo_secuencial not in ["rnn", "lstm", "gru"]:
            raise ValueError("Modelo secuencial no valido")

        # RESULTADOS DE LOS MODELOS

        r6 = None
        r7_transfer = None
        r7_lora = None
        r8 = None

        r9 = {}

        resultado_visual = None
        resultado_secuencial = None

        # UD6, UD7 Y UD8 - VISION ARTIFICIAL

        if image_tensor is not None:

            r6 = run_ud6_cnn(
                image_tensor
            )

            r7_transfer = run_ud7_transfer(
                image_tensor
            )

            r7_lora = run_ud7_lora(
                image_tensor
            )

            r8 = run_ud8_vae(
                image_tensor
            )

            if modelo_visual == "lora":

                resultado_visual = r7_lora

            else:

                resultado_visual = r7_transfer

        # UD9 - MODELOS SECUENCIALES

        if seq_window is not None:

            for arquitectura in [
                "rnn",
                "lstm",
                "gru"
            ]:

                r9[arquitectura] = run_ud9_seq(
                    seq_window,
                    arquitectura=arquitectura,
                    motor=motor,
                    normalizado=normalizado
                )

            resultado_secuencial = r9[
                modelo_secuencial
            ]

        # FUSION TARDIA

        fusion = fusion_tardia(
            resultado_visual,
            resultado_secuencial,
            w_visual=self.w_visual,
            w_seq=self.w_seq
        )

        # RESPUESTA PARA LA CAPA DE PRESENTACION

        return {
            "estado": (
                "OK"
                if image_tensor is not None
                or seq_window is not None
                else "Sin datos"
            ),
            "ud6_cnn": r6,
            "ud7_transfer": r7_transfer,
            "ud7_lora": r7_lora,
            "ud8_latent_vae": r8,
            "ud9_sequences": r9,
            "fusion_tardia": fusion
        }