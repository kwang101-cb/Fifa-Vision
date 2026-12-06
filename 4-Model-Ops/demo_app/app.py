"""Team 8 demo: both computer-vision problems in one local web app.

    python app.py          then open http://127.0.0.1:7860

Tab 1 (goal prediction) shows held-out predictions for any clip in the dataset and runs the deployed video model
live on uploaded clips. Tab 2 (soccer-to-anime) plays the pre-rendered comparison videos with their scores.
See README.md for where the clips and anime results need to be on your computer.
"""
import inspect

import gradio as gr

import demo_data as D

# ----------------------------------------------------------------------------------------------------------------
# Look and feel (Gradio 6 takes theme/css in launch(); Gradio 4-5 take them in Blocks())
# ----------------------------------------------------------------------------------------------------------------
THEME = gr.themes.Soft(primary_hue="violet", secondary_hue="sky", radius_size="lg")
CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto !important;}
#hero {background: linear-gradient(135deg, #f3e8ff 0%, #e0f2fe 55%, #fef9c3 100%);
       border-radius: 24px; padding: 28px 34px; margin-bottom: 8px;
       box-shadow: 0 10px 30px rgba(91, 70, 160, 0.10);}
#hero h1, #hero p {color: #1f2937 !important; margin: 0.2em 0;}
.card {border-radius: 20px !important; padding: 18px !important;
       box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06) !important;}
.note {opacity: 0.85; font-size: 0.95em;}
"""
_style = {"theme": THEME, "css": CSS}
_in_blocks = "theme" in inspect.signature(gr.Blocks.__init__).parameters
BLOCKS_KW = _style if _in_blocks else {}
LAUNCH_KW = {} if _in_blocks else _style

# ----------------------------------------------------------------------------------------------------------------
# Data (loaded once at start-up; nothing heavy happens until someone uploads a clip)
# ----------------------------------------------------------------------------------------------------------------
SHOTS = D.load_shots()
SHOT_CHOICES = D.shot_choices(SHOTS)
SHOTS_DIR = D.shots_data_dir()
N_SHOT_VIDEOS = int(SHOTS["video_path"].notna().sum())

ANIME_DIR, ANIME_TRIED = D.anime_dir()
ANIME = D.load_anime(ANIME_DIR) if ANIME_DIR else None
ANIME_CHOICES = D.anime_choices(ANIME_DIR, ANIME) if ANIME_DIR else []


def show_shot(clip_id):
    if not clip_id:
        return gr.Video(value=None), ""
    path = D.video_of(SHOTS, clip_id)
    return gr.Video(value=path, visible=path is not None), D.shot_result_markdown(SHOTS, clip_id)


def predict_upload(video_path):
    if not video_path:
        return "Upload a clip first."
    try:
        return D.upload_result_markdown(SHOTS, video_path)
    except ValueError as e:                      # e.g. clip shorter than 8.5 s
        return f"**Couldn't score this clip:** {e}"


def show_anime(clip_id):
    if not clip_id or ANIME is None:
        return gr.Video(value=None, visible=False), "", gr.Gallery(value=[], visible=False)
    path = D.anime_video(ANIME_DIR, clip_id)
    stills = D.anime_stills(ANIME_DIR, clip_id)
    return (gr.Video(value=path, visible=path is not None), D.anime_clip_markdown(ANIME, clip_id),
            gr.Gallery(value=stills, visible=bool(stills)))


def shots_status():
    if SHOTS_DIR is None:
        return ("_Shot clips not found on this computer, so videos won't play (the predictions still show). "
                "Set `SHOTS_DATA_DIR` to the `preliminary_training` folder; see the README._")
    return f"_{N_SHOT_VIDEOS} of {len(SHOTS)} shot clips found in `{SHOTS_DIR}`._"


def anime_status():
    if ANIME_DIR is None:
        tried = "\n".join(f"- `{p}`" for p in ANIME_TRIED)
        return ("**Style-transfer results not found on this computer.** Download the Drive folder "
                "`1. Data/action_shots/action_shots/evaluation/part_1` and set `ANIME_RESULTS_DIR` to it "
                f"(see the README). Looked in:\n{tried}")
    n = sum(D.anime_video(ANIME_DIR, c) is not None for _, c in ANIME_CHOICES)
    return f"_{n} of {len(ANIME_CHOICES)} comparison videos found in `{ANIME_DIR}`._"


with gr.Blocks(title="FIFA Vision · Team 8", **BLOCKS_KW) as demo:
    gr.HTML("""
      <div id="hero">
        <h1>FIFA Vision</h1>
        <p>Two computer-vision problems on 2018 and 2022 World Cup broadcast footage.
           ADSP 32023 Advanced Computer Vision · Team 8: Hannah Ko, Kelly Sun, Kevin Wang, Hai Hong Yang</p>
      </div>""")

    # ------------------------------------------------------------------------------------------------------------
    with gr.Tab("1 · Will this shot go in?"):
        gr.Markdown(
            "We show a model the few seconds **before** a shot and ask for the chance it ends in a goal. "
            "The model is a pretrained EfficientNet-B0 that turns 16 frames into features, followed by "
            "logistic regression. Below is how well each predictor ranks goals above misses on matches it "
            "never saw.")
        gr.Markdown(D.overall_shot_table())
        gr.Markdown("**What we found:** the video models barely beat a coin flip. Where the shot was taken "
                    "from predicts goals much better, so the video adds nothing on top of it.",
                    elem_classes="note")

        with gr.Row(equal_height=False):
            with gr.Column(scale=3, elem_classes="card"):
                shot_pick = gr.Dropdown(choices=SHOT_CHOICES, value=SHOT_CHOICES[0][1], filterable=True,
                                        label="Pick a shot (★ = our featured examples)")
                shot_video = gr.Video(label="Broadcast clip (shot at 10.0 s)", interactive=False)
                gr.Markdown(shots_status(), elem_classes="note")
            with gr.Column(scale=2, elem_classes="card"):
                shot_md = gr.Markdown()

        with gr.Accordion("Try your own clip (runs the deployed model live)", open=False):
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    upload = gr.Video(label="Upload a 13-second clip with the shot at 10.0 s", sources=["upload"])
                    go = gr.Button("Predict", variant="primary")
                with gr.Column(scale=2):
                    upload_md = gr.Markdown("_The first prediction takes a few extra seconds while the model "
                                            "loads._")

        shot_pick.change(show_shot, shot_pick, [shot_video, shot_md])
        go.click(predict_upload, upload, upload_md)

    # ------------------------------------------------------------------------------------------------------------
    with gr.Tab("2 · Soccer → anime"):
        gr.Markdown(
            "Can a model redraw real match footage as anime **while keeping the play intact**? There are no "
            "matching pairs of real and anime frames, so both approaches learn without them:\n"
            "- **CycleGAN**, trained from scratch on unpaired soccer and anime frames\n"
            "- **Stable Diffusion anime model** (Counterfeit-V3.0), with and without a style **LoRA** we trained\n\n"
            "Scores on 55 frames from 19 clips in matches the models never trained on:")
        gr.Markdown(D.heldout_anime_table())
        gr.Markdown("**What we found:** neither model does both. CycleGAN keeps the play but barely looks like "
                    "anime; the LoRA model looks most like anime but changes players, shirt numbers and the "
                    "ball. The models run frame by frame on a GPU, so the videos below were rendered in advance.",
                    elem_classes="note")

        with gr.Column(elem_classes="card"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    anime_pick = gr.Dropdown(choices=ANIME_CHOICES,
                                             value=ANIME_CHOICES[0][1] if ANIME_CHOICES else None,
                                             label="Pick an action clip")
                with gr.Column(scale=2):
                    gr.Markdown(anime_status() + "\n\n_These action clips were hand-picked from FIFA/FOX "
                                "highlight videos and may overlap the training footage, so they are a demo, not "
                                "the main test._", elem_classes="note")
            anime_video = gr.Video(label="Top: original | CycleGAN.   Bottom: anime model | anime model + LoRA",
                                   interactive=False)
            anime_md = gr.Markdown()
        anime_stills = gr.Gallery(label="Still frames", columns=2, height="auto", visible=False)

        anime_pick.change(show_anime, anime_pick, [anime_video, anime_md, anime_stills])

    demo.load(show_shot, shot_pick, [shot_video, shot_md])
    demo.load(show_anime, anime_pick, [anime_video, anime_md, anime_stills])


if __name__ == "__main__":
    allowed = [str(p) for p in (SHOTS_DIR, ANIME_DIR) if p is not None]
    demo.launch(allowed_paths=allowed, **LAUNCH_KW)
