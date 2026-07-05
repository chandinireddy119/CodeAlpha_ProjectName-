import glob
import pickle
import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint

SEQUENCE_LENGTH = 50


def get_notes():
    notes = []

    files = glob.glob("*.mid")
    print("MIDI files found:", files)

    for file in files:
        midi = converter.parse(file)
        parts = instrument.partitionByInstrument(midi)

        if parts:
            elements = parts.parts[0].recurse()
        else:
            elements = midi.flat.notes

        for element in elements:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                notes.append('.'.join(str(n) for n in element.normalOrder))

    print("Notes found:", len(notes))

    with open("notes.pkl", "wb") as f:
        pickle.dump(notes, f)

    return notes


def prepare_sequences(notes, n_vocab):
    pitchnames = sorted(set(notes))
    note_to_int = {n: i for i, n in enumerate(pitchnames)}

    network_input = []
    network_output = []

    for i in range(len(notes) - SEQUENCE_LENGTH):
        seq_in = notes[i:i + SEQUENCE_LENGTH]
        seq_out = notes[i + SEQUENCE_LENGTH]

        network_input.append([note_to_int[n] for n in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)

    X = np.reshape(network_input, (n_patterns, SEQUENCE_LENGTH, 1))
    X = X / float(n_vocab)

    y = to_categorical(network_output, num_classes=n_vocab)

    return X, y, pitchnames, note_to_int


def build_model(input_shape, n_vocab):
    model = Sequential()
    model.add(LSTM(256, input_shape=input_shape, return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(256))
    model.add(Dense(256))
    model.add(Dropout(0.3))
    model.add(Dense(n_vocab))
    model.add(Activation("softmax"))

    model.compile(loss="categorical_crossentropy", optimizer="adam")
    return model


def train():
    notes = get_notes()

    if len(notes) < SEQUENCE_LENGTH + 1:
        print("Not enough notes for training.")
        return False

    n_vocab = len(set(notes))

    X, y, _, _ = prepare_sequences(notes, n_vocab)

    model = build_model((X.shape[1], X.shape[2]), n_vocab)

    checkpoint = ModelCheckpoint(
        "model.keras",
        monitor="loss",
        save_best_only=True
    )

    model.fit(
        X,
        y,
        epochs=100,
        batch_size=64,
        callbacks=[checkpoint]
    )

    return True


def generate():
    with open("notes.pkl", "rb") as f:
        notes = pickle.load(f)

    pitchnames = sorted(set(notes))
    n_vocab = len(pitchnames)

    int_to_note = {i: n for i, n in enumerate(pitchnames)}

    X, _, _, _ = prepare_sequences(notes, n_vocab)

    model = load_model("model.keras")

    start = np.random.randint(0, len(X) - 1)

    pattern = list((X[start] * n_vocab).flatten())

    prediction_output = []

    for _ in range(200):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        prediction_input = prediction_input / float(n_vocab)

        prediction = model.predict(prediction_input, verbose=0)

        index = np.argmax(prediction)

        prediction_output.append(int_to_note[index])

        pattern.append(index)
        pattern = pattern[1:]

    create_midi(prediction_output)


def create_midi(prediction_output):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        if "." in pattern:
            notes_in_chord = pattern.split(".")
            notes_list = []

            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                notes_list.append(new_note)

            new_chord = chord.Chord(notes_list)
            new_chord.offset = offset
            output_notes.append(new_chord)

        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp="generated_music.mid")

    print("Generated music saved as generated_music.mid")


if __name__ == "__main__":
    if train():
        generate()