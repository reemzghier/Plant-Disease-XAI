"""Gradio interface for plant disease classification and visual explanation."""

from __future__ import annotations

import argparse

import gradio as gr

from inference import PlantDiseasePredictor


predictor = PlantDiseasePredictor()


def predict_leaf(image):
    """Generate a prediction, ranked class probabilities, and Grad-CAM overlay."""
    result = predictor.predict(image)
    return (
        result["prediction"],
        result["top_three"],
        result["gradcam_overlay"],
    )


def build_app():
    """Create the interactive application."""
    with gr.Blocks(title="Plant Disease Detection") as demo:
        gr.Markdown(
            """
            # Plant Disease Detection with Explainable AI

            Upload a tomato, potato, or corn leaf image to view the predicted
            disease, the three highest class probabilities, and a Grad-CAM
            visualization of the regions that influenced the prediction.
            """
        )

        with gr.Row():
            with gr.Column():
                image_input = gr.Image(
                    type="pil",
                    label="Upload a leaf image",
                    height=360,
                )
                predict_button = gr.Button("Analyze leaf", variant="primary")

            with gr.Column():
                prediction_output = gr.Textbox(
                    label="Predicted disease",
                    interactive=False,
                )
                probabilities_output = gr.Label(
                    label="Top 3 class probabilities",
                    num_top_classes=3,
                )
                gradcam_output = gr.Image(
                    label="Grad-CAM visualization",
                    type="numpy",
                    height=360,
                )

        predict_button.click(
            fn=predict_leaf,
            inputs=image_input,
            outputs=[
                prediction_output,
                probabilities_output,
                gradcam_output,
            ],
        )

        gr.Markdown(
            """
            **Note:** The model was trained using PlantVillage images.
            Predictions on images captured in uncontrolled field conditions
            may be less reliable.
            """
        )

    return demo


def main():
    parser = argparse.ArgumentParser(
        description="Launch the plant disease classification application."
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a temporary public link.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for the local web server.",
    )
    args = parser.parse_args()

    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
