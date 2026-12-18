<h1 align="center">EchoSpaceAR</h1>

<p align="center">
  <b>Visual and spatial simulation of sound for Deaf and Hard of Hearing users</b><br>
  CS 449 / 549 Human–Computer Interaction · Sabancı University · Final project
</p>

<p align="center">
  <img alt="Meta Quest" src="https://img.shields.io/badge/Meta%20Quest-2%20%2F%203-1C2B45?style=flat-square&logo=meta&logoColor=white">
  <img alt="Unity" src="https://img.shields.io/badge/Unity-6000.2-1C2B45?style=flat-square&logo=unity&logoColor=white">
  <img alt="Python" src="https://img.shields.io/badge/Python-YAMNet%20%2B%20Whisper-1C2B45?style=flat-square&logo=python&logoColor=white">
  <img alt="Pilot" src="https://img.shields.io/badge/pilot-N%3D15%20within--subject-FFC440?style=flat-square">
</p>

<p align="center">
  <img alt="EchoSpaceAR: the outside view and the headset HUD for speech, a dog and sirens" src="docs/media/hero.webp" width="100%">
</p>

EchoSpaceAR listens to the room and turns what it hears into short visual cues in the headset: an
icon for *what* the sound is, its position for *where* it comes from, and its colour and pulse for
*how urgent* it is. Speech also gets a live caption. The goal is awareness without adding to the
visual load that Deaf and Hard of Hearing people already carry from sign language, lip-reading and
watching their surroundings.

> *Designing environmental awareness without relying on sound.*

**Final report:** [`Final Report.pdf`](<Final Report.pdf>) ·
**Presentation:** [`EchoSpace-AR_Presentation.pdf`](EchoSpace-AR_Presentation.pdf) ·
**Demo video:** [YouTube](https://www.youtube.com/watch?v=ouUNhELykuU)

---

## Demo

<table>
  <tr>
    <td width="38%" valign="top">
      <a href="https://www.youtube.com/watch?v=ouUNhELykuU"><img alt="Play the demo video on YouTube" src="docs/media/video.webp"></a>
    </td>
    <td width="62%" valign="top">
      <img alt="The headset view: speech with a caption, a dog, then sirens" src="docs/media/hud-demo.webp"><br>
      <sub>What the wearer sees on Meta Quest 3: speech with its caption, a dog, then sirens. The top
      half of the video shows the same moments from outside.</sub>
    </td>
  </tr>
</table>

The frames on this page are taken from the demo video
([`CS 449 Demo Video.mp4`](<CS 449 Demo Video.mp4>), the same clip as on YouTube).

## The cue language

One small, fixed vocabulary, so the wearer learns it once and reads it at a glance.

<table>
  <tr>
    <td width="50%"><img alt="Speech: a green speech icon and the live caption" src="docs/media/hud-speech.webp"></td>
    <td width="50%"><img alt="Music: a blue note icon" src="docs/media/hud-music.webp"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Speech</b> · green, with a live Whisper caption</sub></td>
    <td align="center"><sub><b>Music</b> · blue, low urgency</sub></td>
  </tr>
  <tr>
    <td width="50%"><img alt="Dog: an orange icon placed towards the sound" src="docs/media/hud-dog.webp"></td>
    <td width="50%"><img alt="Sirens: a red icon, highest urgency" src="docs/media/hud-sirens.webp"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Dog</b> · orange, placed towards the source</sub></td>
    <td align="center"><sub><b>Sirens</b> · red, highest urgency, takes priority</sub></td>
  </tr>
</table>

| Channel | Encoding |
|---|---|
| Category | a fixed icon per class, with a one-word label (speech, music, dog, sirens, …) |
| Direction | where the cue sits in the HUD, i.e. which way to turn your head |
| Urgency | colour, pulse strength and priority when events overlap |
| Confidence | low-confidence events are drawn fainter and shorter |

**Clutter rules.** At most two cues are visible at once; under overlap the most urgent one wins;
cues fade out after a short time; the system shows nothing stale when the pipeline stalls. The
planned control is a single on/off toggle for the overlay, chosen with Hick–Hyman (fewer
alternatives, faster decisions) and Fitts (one large, fixed target instead of a menu of small ones).

## How it works

```text
Headset microphone (Quest / Android)
  -> AudioCaptureController.cs       16 kHz mono chunks, POST /audio_chunk
  -> Python pipeline (HTTP :8000)
       YAMNet, reduced to 21 sound classes        1.0 s windows (0.25 s hop in the report)
       faster-whisper "small" for speech            5 s rolling window
       optional Gemini summary of recent events
  -> GET /events (polled every 0.5 s)
  -> BackendEventRouter.cs -> IconManager.cs        icon, direction, urgency, fade
  -> CSV logs for every trial                       reaction time, angle, latency, stereo flags
```

| Folder | What is in it |
|---|---|
| [`Quest2_3/`](Quest2_3) | Unity 6000.2.14f1 project for Meta Quest 2/3 (the main target), Meta XR SDK, HUD and networking scripts |
| [`Android/`](Android) | the same app as a Unity Android build, used to check portability |
| [`Python_Pipeline/server/`](Python_Pipeline/server) | audio pipeline: reduced YAMNet ([`reduced_labels.json`](Python_Pipeline/server/reduced_labels.json)), Whisper STT, HTTP bridge |

<p align="center">
  <img alt="The pilot setup seen from outside" src="docs/media/setup.webp" width="70%"><br>
  <sub>The pilot setup: the participant wears the Quest 3 while the operator triggers scripted events.</sub>
</p>

## Evaluation

A within-subject pilot on Meta Quest 3 compared **no AR feedback** (baseline) with **EchoSpaceAR
cues**, condition order balanced. Participants turned towards each event as quickly and accurately
as they could; direction was scripted so that the ground truth was exact.

**Participants.** N = 15 hearing adults (11 typical hearing, 4 mild hard of hearing), age 22–27
(mean 23.1), 10 men and 5 women. The study was run with hearing participants because of time and
access limits, so it is a feasibility test of the interaction design, not a result for the DHH
population.

### Objective performance

| Metric | Baseline | EchoSpaceAR | Difference [95% CI] | p |
|---|---|---|---|---|
| Reaction time (ms) | 2016.4 ± 48.4 | **1661.0 ± 49.3** | −355.3 [−382.5, −328.2] | < .001 |
| Accuracy (0–1) | 0.62 ± 0.15 | **0.72 ± 0.11** | +0.10 [0.00, 0.19] | .048 |
| Mean absolute angular error (°) | 31.6 ± 7.0 | **26.2 ± 7.2** | −5.4 [−11.2, 0.3] | .063 |
| Success within 15° (0–1) | 0.38 ± 0.12 | **0.61 ± 0.12** | +0.23 [0.13, 0.33] | < .001 |

<sub>Participant-level means ± standard error.</sub>

<p align="center">
  <img alt="Reaction time by condition" src="docs/media/fig-reaction-time.webp" width="49%">
  <img alt="Success within 15 degrees by condition" src="docs/media/fig-success-15.webp" width="49%">
</p>
<p align="center">
  <img alt="Accuracy by condition" src="docs/media/fig-accuracy.webp" width="49%">
  <img alt="Mean absolute angular error by condition" src="docs/media/fig-angular-error.webp" width="49%">
</p>

### Acceptance and usability

- **Technology Acceptance Model** (Turkish version, 28 items, negative items reverse-coded):
  Perceived Usefulness **4.04** (SD 0.12), Perceived Ease of Use **3.99** (SD 0.15), Low Friction
  **4.04** (SD 0.27) on a 1–5 scale.
- **System Usability Scale:** mean **66.9** (SD 6.7), the usual range for an early end-to-end
  prototype.

<p align="center">
  <img alt="TAM subscale scores" src="docs/media/fig-tam.webp" width="49%">
  <img alt="SUS distribution" src="docs/media/fig-sus.webp" width="49%">
</p>

### Engineering diagnostics

EchoSpaceAR added end-to-end latency (about 200 ms against about 100 ms for the baseline) and
showed more latency spikes and stereo problems. Late or unreliable cues cost trust, so the report
treats these as usability problems, not only engineering ones.

<p align="center">
  <img alt="Mean system latency by condition" src="docs/media/fig-latency.webp" width="49%">
  <img alt="Latency spike and stereo issue rates" src="docs/media/fig-spikes.webp" width="49%">
</p>

## Limitations and next steps

- Hearing participants instead of DHH users; the next cycle moves to co-design and testing with
  accessibility partners.
- Direction was scripted rather than estimated from the microphones; field tests should use real
  direction inference.
- Next iteration: steadier latency, more reliable stereo direction, one clear cue under overlap,
  and the overlay toggle measured with Fitts-style metrics (selection time, errors, throughput).

## Running it

**Pipeline** (Python 3.11):

```bash
cd Python_Pipeline/server
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python Pipeline.py            # or ./start_pipeline.sh
```

On macOS, `brew install portaudio` if `sounddevice` fails. Model notes are in
[`Python_Pipeline/server/README.md`](Python_Pipeline/server/README.md).

**Headset:** open `Quest2_3/` in Unity 6000.2.14f1, set `baseUrl` on `BackendHttpClient` to the
machine running the pipeline (same network, port 8000) and build to a Quest 2/3.
`Android/` builds the same way for a phone.

## Team

| Member | Role |
|---|---|
| Alper Çamlı | Team lead, Unity / Python developer |
| Mehmet Selman Yılmaz | AR developer, data analyst |
| Korhan Erdoğdu | Android developer, VR graphics |
| Emre Berk Hamarat | Hardware coordinator |
| Şeyma Kalender | Behavioral data analyst |
| Zeynep Şahin | UI/UX researcher |

## References

Selected; the full list is in the [final report](<Final Report.pdf>).

1. Findlater, L., et al. (2019). Deaf and hard-of-hearing individuals' preferences for wearable and mobile sound awareness technologies. *ASSETS '19*.
2. Luna, S., Mojib, S., Tigwell, G., Papangelis, K., & Xu, J. (2024). Investigating visual scanning in augmented reality: Insights from Deaf and Hard of Hearing users. *ASSETS '24*.
3. Mirzaei, M., Kan, P., & Kaufmann, H. (2021). Head-up display of spatial sound sources in virtual reality for individuals who are Deaf or Hard of Hearing. *IEEE VR 2021*.
4. Li, Z., Connell, S., Dannels, W., & Peiris, R. (2022). SoundVizVR: Sound indications allowing Deaf or Hard-of-Hearing users to find noises in virtual reality. *ASSETS '22*.
5. Hick, W. E. (1952); Hyman, R. (1953); Fitts, P. M. (1954).
6. Davis, F. D. (1989). Perceived usefulness, perceived ease of use, and user acceptance of information technology. *MIS Quarterly*.
7. Brooke, J. (1996). SUS: A "quick and dirty" usability scale.
