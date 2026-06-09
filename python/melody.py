import math


A4_FREQUENCY = 440.0
A4_MIDI_NUMBER = 69


NOTE_NAMES = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}


SECTIONS = [
    {
        "title": "Canon in D — Section 1",
        "bpm": 72,
        "melody": [
            {"note": "D4", "beats": 1.0},
            {"note": "F#4", "beats": 1.0},
            {"note": "A4", "beats": 1.0},
            {"note": "B4", "beats": 1.0},
            {"note": "A4", "beats": 1.0},
            {"note": "F#4", "beats": 1.0},
            {"note": "G4", "beats": 1.0},
            {"note": "A4", "beats": 1.0},
            {"note": "D5", "beats": 2.0},
        ],
    },
    {
        "title": "Canon in D — Section 2",
        "bpm": 72,
        "melody": [
            {"note": "A4", "beats": 1.0},
            {"note": "B4", "beats": 1.0},
            {"note": "C#5", "beats": 1.0},
            {"note": "D5", "beats": 1.0},
            {"note": "E5", "beats": 1.0},
            {"note": "D5", "beats": 1.0},
            {"note": "C#5", "beats": 1.0},
            {"note": "B4", "beats": 1.0},
            {"note": "A4", "beats": 2.0},
        ],
    },
    {
        "title": "Canon in D — Section 3",
        "bpm": 72,
        "melody": [
            {"note": "D5", "beats": 1.0},
            {"note": "A4", "beats": 1.0},
            {"note": "B4", "beats": 1.0},
            {"note": "F#4", "beats": 1.0},
            {"note": "G4", "beats": 1.0},
            {"note": "D4", "beats": 1.0},
            {"note": "G4", "beats": 1.0},
            {"note": "A4", "beats": 2.0},
        ],
    },
]


MELODY = SECTIONS[0]["melody"]


def beats_to_seconds(beats, bpm):
    seconds_per_beat = 60.0 / bpm
    note_duration_seconds = seconds_per_beat * beats
    return note_duration_seconds


def split_note_name(note_name):
    note_name = note_name.strip()

    if len(note_name) < 2:
        raise ValueError("Invalid note name: " + note_name)

    if len(note_name) >= 3 and note_name[1] in ["#", "b"]:
        pitch_class = note_name[:2]
        octave = int(note_name[2:])
    else:
        pitch_class = note_name[0]
        octave = int(note_name[1:])

    return pitch_class, octave


def note_to_midi(note_name):
    pitch_class, octave = split_note_name(note_name)

    if pitch_class not in NOTE_NAMES:
        raise ValueError("Invalid pitch class: " + pitch_class)

    midi_number = 12 * (octave + 1) + NOTE_NAMES[pitch_class]
    return midi_number


def note_to_freq(note_name):
    midi_number = note_to_midi(note_name)

    semitone_distance_from_a4 = midi_number - A4_MIDI_NUMBER
    frequency = A4_FREQUENCY * (2 ** (semitone_distance_from_a4 / 12))

    return frequency


def freq_to_cents_error(detected_freq, expected_freq):
    if detected_freq <= 0 or expected_freq <= 0:
        return 0.0

    frequency_ratio = detected_freq / expected_freq
    cents_error = 1200.0 * math.log2(frequency_ratio)

    return cents_error


def closest_note_name(freq):
    if freq <= 0:
        return "--"

    semitone_distance_from_a4 = round(12 * math.log2(freq / A4_FREQUENCY))
    midi_number = A4_MIDI_NUMBER + semitone_distance_from_a4

    octave = midi_number // 12 - 1

    sharp_note_names = [
        "C", "C#", "D", "D#", "E", "F",
        "F#", "G", "G#", "A", "A#", "B"
    ]

    pitch_class_index = midi_number % 12
    pitch_class = sharp_note_names[pitch_class_index]

    return f"{pitch_class}{octave}"