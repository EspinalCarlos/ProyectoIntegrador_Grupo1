import math


def fusion_tardia(
    resultado_visual,
    resultado_secuencial,
    w_visual=0.55,
    w_seq=0.45
):

    if resultado_visual is None or resultado_secuencial is None:

        return {
            "estado": "Datos insuficientes",
            "score_combinado": None,
            "alerta_critica": None
        }

    if not math.isclose(w_visual + w_seq, 1.0):
        raise ValueError("Los pesos deben sumar 1")

    if min(w_visual, w_seq) < 0:
        raise ValueError("Los pesos deben ser positivos")

    # RIESGO DE DEFECTO VISUAL

    prob_normal = resultado_visual[
        "probabilidades"
    ]["good"]

    riesgo_visual = 1 - prob_normal

    # RIESGO DE DEGRADACION DEL MOTOR

    rul = resultado_secuencial["rul"]

    riesgo_secuencial = 1 - (rul / 125)

    riesgo_secuencial = max(
        0.0,
        min(1.0, riesgo_secuencial)
    )

    # FUSION PONDERADA

    score = (
        w_visual * riesgo_visual
        + w_seq * riesgo_secuencial
    )

    alerta_critica = score >= 0.75

    if alerta_critica:

        nivel = "Critico"

        recomendacion = (
            "Priorizar inspeccion de la maquinaria "
            "y verificar los defectos detectados."
        )

    elif score >= 0.50:

        nivel = "Alto"

        recomendacion = (
            "Programar una inspeccion preventiva."
        )

    elif score >= 0.25:

        nivel = "Moderado"

        recomendacion = (
            "Mantener seguimiento de la maquinaria."
        )

    else:

        nivel = "Bajo"

        recomendacion = (
            "Continuar monitoreando los indicadores."
        )

    return {
        "estado": "OK",
        "riesgo_visual": round(riesgo_visual, 4),
        "riesgo_secuencial": round(
            riesgo_secuencial, 4
        ),
        "peso_visual": w_visual,
        "peso_secuencial": w_seq,
        "score_combinado": round(score, 4),
        "alerta_critica": alerta_critica,
        "nivel_riesgo": nivel,
        "recomendacion": recomendacion
    }