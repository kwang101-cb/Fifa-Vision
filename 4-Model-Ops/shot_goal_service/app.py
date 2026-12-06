"""Gradio demo: upload a 13 s shot clip, get a goal probability.   python app.py"""
import gradio as gr

from predictor import GoalPredictor

predictor = GoalPredictor()


def run(video_path):
    if video_path is None:
        return "Upload a clip first."
    r = predictor.predict(video_path)
    return (f"Goal probability: {r['goal_probability']:.1%}\n"
            f"Average shot in training: {r['base_rate']:.1%}\n\n"
            "Caution: this video-only model is close to chance (ROC-AUC ~0.55 in cross-validation). "
            "Treat the number as a rough signal, not a prediction to rely on.")


gr.Interface(
    fn=run,
    inputs=gr.Video(label="Shot clip (13 s, shot at 10.0 s)"),
    outputs=gr.Textbox(label="Result"),
    title="Shot goal predictor (Problem 1)",
    description="Uses only frames from 4.0-8.5 s of the clip (before the shot), so the outcome cannot leak in.",
    flagging_mode="never",
).launch()
