"""
Entity 1: Sensing + Practice Interface.

what it does:
- tempo-based note duration
- hold-progress bar showing how long the current note must be sustained
- staff / note preview that visually shows the expected note on a musical staff ( the famous 5 lines)
- Retry and Next Section buttons
- short success pause after each correct note
- receives wrist posture feedback from Wekinator through Processing
- shows a wrist warning and plays a beep when the wrist is bent
"""

"""
this file is divide into 8 sections: 
Imports
Constants (e.g., Port, Sample Rate, Tolerance)
Application State Definition
OSC Communication
Melody and Reset Functions
Audio Detection in audio_callback
UI Rendering with Pygame
Main Function (Execution)
"""

import threading
import time
import math
from dataclasses import dataclass

import numpy as np
import pygame
import sounddevice as sd
from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import ThreadingOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient

from melody import SECTIONS, note_to_freq, closest_note_name, freq_to_cents_error, beats_to_seconds
from pitch_utils import detect_pitch_autocorrelation, rms_volume, StabilityTracker


# ports on which the program is listening
ML_RENDERER_IP = "127.0.0.1"
ML_RENDERER_PORT = 9000

SENSING_LISTEN_IP = "127.0.0.1"
SENSING_LISTEN_PORT = 9001

POSTURE_LISTEN_IP = "127.0.0.1"
POSTURE_LISTEN_PORT = 9003

POSTURE_RENDERER_IP = "127.0.0.1"
POSTURE_RENDERER_PORT = 9002


# rate: number of samples read in second(the quality) / block_size number of samples as input
SAMPLE_RATE = 44100
BLOCK_SIZE = 4096


SUCCESS_PAUSE_SECONDS = 1.25  # to be successful: The system accepts a note only if the pitch is close enough, loud enough, and stable enough.
PITCH_TOLERANCE_CENTS = 40  # if the error is ±40 cent then it is success
MIN_VOLUME = 0.0005
MAX_STABILITY = 0.08


@dataclass
class SharedState:  # alive memory of the program
    section_index: int = 0
    current_index: int = 0
    detected_freq: float = 0.0
    detected_note: str = "--"
    pitch_error: float = 0.0
    volume: float = 0.0
    stability: float = 0.0
    feedback_state: str = "waiting"
    feedback_confidence: float = 0.0
    last_correct_time: float = 0.0
    completed: bool = False
    pause_until: float = 0.0
    pending_advance: bool = False
    required_hold: float = 0.0
    hold_progress: float = 0.0

    posture_state: str = "not_connected"
    posture_class: int = 0
    posture_confidence: float = 0.0
    posture_last_time: float = 0.0


state = SharedState()
state_lock = threading.Lock()  # lock it to prevent multi-threading ruining the state of the program
osc_client = SimpleUDPClient(ML_RENDERER_IP, ML_RENDERER_PORT)
posture_client = SimpleUDPClient(POSTURE_RENDERER_IP, POSTURE_RENDERER_PORT)
stability_tracker = StabilityTracker(max_len=8)


def current_melody():
    return SECTIONS[state.section_index]["melody"]


def reset_current_section():  # for retry button
    with state_lock:
        state.current_index = 0
        state.detected_freq = 0.0
        state.detected_note = "--"
        state.pitch_error = 0.0
        state.volume = 0.0
        state.stability = 0.0
        state.feedback_state = "waiting"
        state.feedback_confidence = 0.0
        state.last_correct_time = 0.0
        state.completed = False
        state.pause_until = 0.0
        state.pending_advance = False
        state.required_hold = 0.0
        state.hold_progress = 0.0


def go_to_next_section():
    with state_lock:
        state.section_index = (state.section_index + 1) % len(SECTIONS)  # this is for the last section to be in the loop
    reset_current_section()


def feedback_handler(address, feedback_state, confidence, pitch_error_cents):
    with state_lock:
        if state.feedback_state != "correct":
            state.feedback_state = str(feedback_state)
        state.feedback_confidence = float(confidence)


def start_feedback_server():  # open one osc server and whenever you see "/violin/feedback" run feedback_handler
    dispatcher = Dispatcher()
    dispatcher.map("/violin/feedback", feedback_handler)
    server = ThreadingOSCUDPServer((SENSING_LISTEN_IP, SENSING_LISTEN_PORT), dispatcher)
    server.serve_forever()


def wekinator_posture_handler(address, raw_class):
    posture_class = int(round(float(raw_class)))

    if posture_class == 1:
        posture_state = "wrist_ok"
    elif posture_class == 2:
        posture_state = "wrist_bent"
    else:
        posture_state = "unknown"

    with state_lock:
        state.posture_class = posture_class
        state.posture_state = posture_state
        state.posture_confidence = 1.0
        state.posture_last_time = time.time()

    try:
        posture_client.send_message(
            "/violin/posture",
            [posture_class, posture_state, 1.0],
        )
    except Exception:
        pass


def start_posture_server():
    dispatcher = Dispatcher()

    dispatcher.map("/wek/outputs", wekinator_posture_handler)

    server = ThreadingOSCUDPServer(
        (POSTURE_LISTEN_IP, POSTURE_LISTEN_PORT),
        dispatcher,
    )

    print(f"[Sensing] Listening for Wekinator posture on {POSTURE_LISTEN_IP}:{POSTURE_LISTEN_PORT}")
    server.serve_forever()

"""
the next two functions are mainly for visual purposes with a little help, I added a simple staff preview to show the expected note visually, not only as text.
I map the note name to a diatonic step. Then I compare it to E4, which is the bottom line of the treble staff, and shift the note position up or down.
"""


def note_name_to_step(note_name: str) -> int:
    name = note_name.strip()

    if not name or name == "--":
        return note_name_to_step("E4")

    if len(name) >= 3 and name[1] in ["#", "b"]:
        letter = name[0]
        octave = int(name[2:])
    else:
        letter = name[0]
        octave = int(name[1:])

    order = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
    return octave * 7 + order[letter]


def draw_staff_note(screen, note_name, x, y, w, h, colors, font_small, font_med):
    panel = pygame.Rect(x, y, w, h)
    pygame.draw.rect(screen, colors["panel"], panel, border_radius=22)
    pygame.draw.rect(screen, colors["card_border"], panel, 2, border_radius=22)

    title = font_small.render("Expected Note", True, colors["muted"])
    screen.blit(title, title.get_rect(center=(x + w // 2, y + 26)))

    # Staff geometry
    staff_left = x + 45
    staff_right = x + w - 35
    mid_y = y + 103
    line_gap = 14
    staff_lines_y = [
        mid_y - 2 * line_gap,
        mid_y - line_gap,
        mid_y,
        mid_y + line_gap,
        mid_y + 2 * line_gap,
    ]

    for ly in staff_lines_y:
        pygame.draw.line(screen, colors["text"], (staff_left, ly), (staff_right, ly), 2)

    # Determine note position
    step = note_name_to_step(note_name)
    e4_step = note_name_to_step("E4")  # E4 bottom line in treble staff
    offset = step - e4_step
    note_x = staff_left + 125
    note_y = staff_lines_y[-1] - offset * (line_gap / 2)

    # Ledger lines if needed
    low_line_step = e4_step
    high_line_step = note_name_to_step("F5")

    if step < low_line_step:
        s = low_line_step
        while s >= step:
            if (low_line_step - s) % 2 == 0:
                y_line = staff_lines_y[-1] + (low_line_step - s) * (line_gap / 2)
                pygame.draw.line(screen, colors["text"], (note_x - 18, y_line), (note_x + 18, y_line), 2)
            s -= 1

    if step > high_line_step:
        s = high_line_step
        while s <= step:
            if (s - high_line_step) % 2 == 0:
                y_line = staff_lines_y[0] - (s - high_line_step) * (line_gap / 2)
                pygame.draw.line(screen, colors["text"], (note_x - 18, y_line), (note_x + 18, y_line), 2)
            s += 1

    # Accidental text if needed
    accidental = ""
    if len(note_name) >= 3 and note_name[1] in ["#", "b"]:
        accidental = note_name[1]

    if accidental:
        acc_surf = font_med.render(accidental, True, colors["text"])
        screen.blit(acc_surf, (note_x - 38, note_y - 22))

    # Draw notehead and stem
    pygame.draw.ellipse(screen, colors["current"], (note_x - 13, note_y - 9, 26, 18))
    pygame.draw.ellipse(screen, colors["text"], (note_x - 13, note_y - 9, 26, 18), 2)
    pygame.draw.line(screen, colors["text"], (note_x + 12, note_y), (note_x + 12, note_y - 48), 3)

    # Note name under the staff. Only one label is drawn here.
    note_label = font_med.render(note_name, True, colors["current"])
    screen.blit(note_label, note_label.get_rect(center=(x + w // 2, y + h - 30)))


""" 
======== staff representation finishes ============
"""


def audio_callback(indata, frames, time_info, status):
    if status:
        print("[Audio]", status)

    samples = np.copy(indata[:, 0]) if indata.ndim > 1 else np.copy(indata)  # get the sample from microphone input;
    # we got a table of audio row for samples and col for audio channels if mono => we only have one channel if stereo we only take the first channel

    volume = rms_volume(samples)  # rms for avg of values we want to see if it is silent or not
    detected_freq = detect_pitch_autocorrelation(samples, SAMPLE_RATE)  # detect freq of the note the user has played
    stability = stability_tracker.update(detected_freq)
    now = time.time()

    with state_lock:  # we wanna change the state so we lock it so that nothing can modify it in threading
        if state.completed:
            return  # no more analyzing

        melody = current_melody()

        # pending_advance ; program is ready to move to the next note before that; do the following: pending_advance = True iff the current note has successfully passed
        if state.pending_advance:
            state.feedback_state = "correct"  # keep the state in pause time
            state.hold_progress = 1.0  # show the progress bar complete

            if now >= state.pause_until:
                state.current_index += 1  # note index

                # restart everything bcz now we are on the next note
                state.pending_advance = False
                state.pause_until = 0.0
                state.last_correct_time = 0.0
                state.required_hold = 0.0
                state.hold_progress = 0.0

                if state.current_index >= len(melody):
                    state.completed = True

            return  # if section is completed exit the func and don't get any new audio sample

        current_index = state.current_index
        expected_note = melody[current_index]["note"]
        expected_freq = note_to_freq(expected_note)

        if detected_freq > 0:  # if the program manage to find any freq from the environment : any freq = we have a sound nearby
            pitch_error = freq_to_cents_error(detected_freq, expected_freq)
            detected_note = closest_note_name(detected_freq)
        else:
            pitch_error = 0.0
            detected_note = "--"

        # rewrite the memory
        state.detected_freq = detected_freq
        state.detected_note = detected_note
        state.volume = volume
        state.stability = stability
        state.pitch_error = pitch_error

        bpm = float(SECTIONS[state.section_index].get("bpm", 72))  # get the bpm if existed, else default == 72
        beats = float(melody[current_index].get("beats", 1.0))  # beats for each note on the section
        required_hold = beats_to_seconds(beats, bpm)

        # formula for duration(in seconds) = (60 / bpm) * beats ; I want it for the progress-bar
        state.required_hold = required_hold

        if detected_freq <= 0 or volume < MIN_VOLUME:
            state.feedback_state = "silent"
            state.last_correct_time = 0.0
            state.hold_progress = 0.0

        elif stability > MAX_STABILITY:  # we have sound but it is unstable
            state.feedback_state = "unstable"
            state.last_correct_time = 0.0
            state.hold_progress = 0.0

        elif abs(pitch_error) <= PITCH_TOLERANCE_CENTS:  # if the note is correct:
            state.feedback_state = "correct"

            if state.last_correct_time == 0.0:
                state.last_correct_time = now  # starting from now; count input as correct

            elapsed = now - state.last_correct_time
            state.hold_progress = min(
                1.0,
                elapsed / max(required_hold, 0.001),
            )  # this for filling out the progress-bar ; max(required_hold, 0.001) this is for safety so if hold == 0.0 we are okay

            if elapsed >= required_hold:
                state.pending_advance = True
                state.pause_until = now + SUCCESS_PAUSE_SECONDS
                state.last_correct_time = 0.0
                state.hold_progress = 1.0

        # if not silent and unstable but we got error:
        elif pitch_error > PITCH_TOLERANCE_CENTS:
            state.feedback_state = "sharp"
            state.last_correct_time = 0.0
            state.hold_progress = 0.0

        else:
            state.feedback_state = "flat"
            state.last_correct_time = 0.0
            state.hold_progress = 0.0

    try:
        osc_client.send_message(
            "/violin/features",
            [
                int(current_index),
                float(expected_freq),
                float(detected_freq),
                float(pitch_error),
                float(volume),
                float(stability),
            ],
        )
    except Exception:
        pass


def start_audio_stream():  # Start the microphone and keep listening.
    print("[Sensing] Starting microphone stream...")
    with sd.InputStream(channels=1, samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE, callback=audio_callback):
        while True:  # keeps mic on forever
            time.sleep(0.1)  # This makes the loop pause for 0.1 seconds each time. Because we do not want the loop to use the computer’s CPU aggressively.


"""
the 2 following functions are for UI purposes
screen → the Pygame window
rect → the button rectangle
text → the text written on the button
font → the font used for the text
bg → background color of the button
fg → text color of the button
"""


# helper function
def draw_button(screen, rect, text, font, bg, fg=(47, 63, 84)):
    shadow = rect.move(0, 5)

    pygame.draw.rect(screen, (221, 230, 242), shadow, border_radius=18)
    pygame.draw.rect(screen, bg, rect, border_radius=18)
    pygame.draw.rect(screen, (255, 255, 255), rect, 2, border_radius=18)

    label = font.render(text, True, fg)
    screen.blit(label, label.get_rect(center=rect.center))


def draw_text_center(screen, text, font, color, center_x, y):
    surface = font.render(text, True, color)
    rect = surface.get_rect(midtop=(center_x, y))
    screen.blit(surface, rect)


def get_posture_display(posture_state, posture_last_time):
    if posture_last_time == 0:
        return "not_connected"

    age = time.time() - posture_last_time

    if age > 2.5:
        return "not_connected"

    return posture_state

def draw_posture_warning(screen, posture_display, posture_class, colors, font_med, font_small):
    box = pygame.Rect(850, 505, 345, 105)

    if posture_display == "wrist_ok":
        border_color = colors["correct"]
        title = "Wrist OK"
        subtitle = "Good posture"

    elif posture_display == "wrist_bent":
        blink = int(time.time() * 4) % 2 == 0
        border_color = colors["sharp"] if blink else colors["unstable"]
        title = "Wrist warning"
        subtitle = "Keep it straight"

    else:
        border_color = colors["silent"]
        title = "Wrist not connected"
        subtitle = "Run receiver"

    pygame.draw.rect(screen, colors["panel"], box, border_radius=20)
    pygame.draw.rect(screen, border_color, box, 3, border_radius=20)

    title_surface = font_small.render(title, True, border_color)
    screen.blit(title_surface, title_surface.get_rect(center=(1022, 535)))

    subtitle_surface = font_small.render(subtitle, True, colors["muted"])
    screen.blit(subtitle_surface, subtitle_surface.get_rect(center=(1022, 565)))

    class_surface = font_small.render(f"class {posture_class}", True, colors["muted"])
    screen.blit(class_surface, class_surface.get_rect(center=(1022, 592)))

def draw_practice_interface():
    pygame.init()
    pygame.mixer.init(frequency=44100, size=-16, channels=1)

    screen = pygame.display.set_mode((1220, 700))
    pygame.display.set_caption("simplyViolin")
    clock = pygame.time.Clock()

    font_big = pygame.font.SysFont("Arial", 64, bold=True)
    font_med = pygame.font.SysFont("Arial", 32, bold=True)
    font_small = pygame.font.SysFont("Arial", 22)
    font_button = pygame.font.SysFont("Arial", 21, bold=True)

    colors = {
        "bg": (248, 250, 252),
        "panel": (232, 240, 248),
        "text": (52, 73, 102),
        "muted": (115, 132, 156),

        "correct": (110, 181, 127),
        "sharp": (211, 124, 124),
        "flat": (211, 124, 124),
        "unstable": (210, 127, 70),
        "silent": (182, 194, 210),
        "waiting": (182, 194, 210),

        "current": (161, 205, 244),
        "button": (170, 214, 248),
        "button2": (186, 230, 201),
        "progress_bg": (220, 228, 238),
        "card_border": (255, 255, 255),
    }

    retry_rect = pygame.Rect(865, 36, 130, 46)
    next_rect = pygame.Rect(1010, 36, 170, 46)

    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if retry_rect.collidepoint(event.pos):
                    reset_current_section()
                elif next_rect.collidepoint(event.pos):
                    go_to_next_section()

        with state_lock:
            section_index = state.section_index
            section_title = SECTIONS[section_index]["title"]
            section_bpm = SECTIONS[section_index].get("bpm", 72)
            melody = list(SECTIONS[section_index]["melody"])
            current_index = state.current_index
            detected_note = state.detected_note
            detected_freq = state.detected_freq
            pitch_error = state.pitch_error
            volume = state.volume
            stability = state.stability
            feedback = state.feedback_state
            completed = state.completed
            pending_advance = state.pending_advance
            required_hold = state.required_hold
            hold_progress = state.hold_progress

            posture_state = state.posture_state
            posture_class = state.posture_class
            posture_last_time = state.posture_last_time

        left_center_x = 420
        right_center_x = 1020

        posture_display = get_posture_display(posture_state, posture_last_time)

        screen.fill(colors["bg"])

        draw_text_center(
            screen,
            "simplyViolin",
            font_med,
            colors["text"],
            left_center_x,
            24,
        )

        draw_text_center(
            screen,
            f"{section_title}  |  Tempo: {section_bpm} BPM",
            font_small,
            colors["muted"],
            left_center_x,
            62,
        )

        draw_button(screen, retry_rect, "Retry", font_button, colors["button"])
        draw_button(screen, next_rect, "Next Section", font_button, colors["button2"])

        # Melody boxes
        x = 40
        y = 115
        box_w = min(92, int((820 - 40) / max(1, len(melody))) - 8)
        box_h = 72
        gap = 8

        for i, item in enumerate(melody):
            note = item["note"]

            if completed or i < current_index:
                color = colors["correct"]

            elif i == current_index:
                if feedback in ["sharp", "flat"]:
                    color = colors["sharp"]
                elif feedback == "unstable":
                    color = colors["unstable"]
                elif feedback == "correct":
                    color = colors["correct"]
                else:
                    color = colors["current"]

            else:
                color = colors["panel"]

            rect = pygame.Rect(x + i * (box_w + gap), y, box_w, box_h)
            pygame.draw.rect(screen, color, rect, border_radius=14)

            label = font_med.render(note, True, colors["text"])
            screen.blit(label, label.get_rect(center=rect.center))

        # Staff view / real note image section
        if completed:
            expected_note = "--"

            completed_panel = pygame.Rect(860, 115, 320, 210)
            pygame.draw.rect(screen, colors["panel"], completed_panel, border_radius=22)
            pygame.draw.rect(screen, colors["card_border"], completed_panel, 2, border_radius=22)

            draw_text_center(
                screen,
                "Section Completed",
                font_med,
                colors["correct"],
                right_center_x,
                175,
            )

            draw_text_center(
                screen,
                "Click Retry or Next Section",
                font_small,
                colors["muted"],
                right_center_x,
                225,
            )

        else:
            expected_note = melody[current_index]["note"]
            draw_staff_note(screen, expected_note, 860, 115, 320, 210, colors, font_small, font_med)

        main_text = "Section Completed!" if completed else f"Play: {expected_note}"
        draw_text_center(screen, main_text, font_big, colors["text"], left_center_x, 220)

        feedback_color = colors.get(feedback, colors["waiting"])

        draw_text_center(
            screen,
            f"Feedback: {feedback.upper()}",
            font_med,
            feedback_color,
            left_center_x,
            310,
        )

        # Hold progress bar
        bar_x, bar_y, bar_w, bar_h = 40, 385, 760, 28

        pygame.draw.rect(
            screen,
            colors["progress_bg"],
            (bar_x, bar_y, bar_w, bar_h),
            border_radius=14,
        )

        fill_w = int(bar_w * max(0.0, min(1.0, hold_progress)))

        if fill_w > 0:
            pygame.draw.rect(
                screen,
                feedback_color if feedback == "correct" else colors["current"],
                (bar_x, bar_y, fill_w, bar_h),
                border_radius=14,
            )

        pygame.draw.rect(
            screen,
            colors["text"],
            (bar_x, bar_y, bar_w, bar_h),
            2,
            border_radius=14,
        )

        draw_text_center(
            screen,
            f"Hold progress: {hold_progress * required_hold:.2f}s / {required_hold:.2f}s",
            font_small,
            colors["muted"],
            left_center_x,
            420,
        )

        if feedback == "correct" and not completed:
            success_surface = font_med.render("♪ Great!", True, colors["correct"])
            screen.blit(success_surface, success_surface.get_rect(center=(left_center_x + 250, 325)))

            pulse_radius = 28 + int(7 * abs(math.sin(time.time() * 8)))
            pygame.draw.circle(screen, colors["correct"], (left_center_x + 350, 325), pulse_radius, 4)

            if pending_advance:
                pause_surface = font_small.render("Preparing next note...", True, colors["muted"])
                screen.blit(pause_surface, pause_surface.get_rect(center=(left_center_x + 270, 372)))

        if completed:
            draw_text_center(
                screen,
                "Nice! Click Retry or Next Section.",
                font_med,
                colors["correct"],
                left_center_x,
                455,
            )

        info_y = 470 if not completed else 515

        draw_text_center(
            screen,
            f"Detected: {detected_note} / {detected_freq:.1f} Hz",
            font_small,
            colors["muted"],
            left_center_x,
            info_y,
        )

        draw_text_center(
            screen,
            f"Pitch error: {pitch_error:+.1f} cents",
            font_small,
            colors["muted"],
            left_center_x,
            info_y + 30,
        )

        draw_text_center(
            screen,
            f"Volume: {volume:.3f}    Stability: {stability:.4f}",
            font_small,
            colors["muted"],
            left_center_x,
            info_y + 60,
        )

        # Pitch meter
        meter_x = 860
        meter_y = 400
        meter_w = 320
        meter_h = 28

        pygame.draw.rect(
            screen,
            colors["panel"],
            (meter_x, meter_y, meter_w, meter_h),
            border_radius=10,
        )

        pygame.draw.line(
            screen,
            colors["text"],
            (meter_x + meter_w // 2, meter_y - 8),
            (meter_x + meter_w // 2, meter_y + meter_h + 8),
            2,
        )

        clamped = max(-100, min(100, pitch_error))
        marker_x = meter_x + meter_w // 2 + int((clamped / 100) * (meter_w // 2))

        pygame.draw.circle(
            screen,
            feedback_color,
            (marker_x, meter_y + meter_h // 2),
            14,
        )

        flat_label = font_small.render("flat", True, colors["muted"])
        sharp_label = font_small.render("sharp", True, colors["muted"])

        screen.blit(flat_label, (meter_x, meter_y + 38))
        screen.blit(sharp_label, (meter_x + meter_w - 60, meter_y + 38))

        draw_posture_warning(
            screen,
            posture_display,
            posture_class,
            colors,
            font_med,
            font_small,
        )

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


def main():
    server_thread = threading.Thread(target=start_feedback_server, daemon=True)
    server_thread.start()

    posture_thread = threading.Thread(target=start_posture_server, daemon=True)
    posture_thread.start()

    audio_thread = threading.Thread(target=start_audio_stream, daemon=True)
    audio_thread.start()

    draw_practice_interface()


if __name__ == "__main__":
    main()