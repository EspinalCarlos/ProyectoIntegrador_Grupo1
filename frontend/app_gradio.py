# Capa 3 — Interfaz Interactiva Desacoplada (Gradio) · Proyecto Final RNAP (UD10)
import json
from backend.pipeline import RNAPBackendService

backend_svc = RNAPBackendService()

def inferir_ui(imagen_in, serie_csv_in):
    dto = backend_svc.predict_multimodal(image_tensor=imagen_in, seq_window=serie_csv_in)
    return json.dumps(dto, indent=2, ensure_ascii=False)

if __name__ == '__main__':
    import gradio as gr
    demo = gr.Interface(
        fn=inferir_ui,
        inputs=[gr.Image(label='Imagen de Entrada (UD6–UD8)'), gr.File(label='Serie Temporal CSV (UD9)')],
        outputs=gr.Code(label='Salida Deep Learning + Fusión Tardía (DTO Capa 2)', language='json'),
        title='Proyecto Final Integrador RNAP — 3 Capas + Ablación (UD6–UD10)'
    )
    demo.launch()
