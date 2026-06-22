import glob
import numpy as np

from music21 import converter
from music21 import instrument
from music21 import note
from music21 import stream

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import LSTM
from tensorflow.keras.utils import to_categorical

# -----------------------------------
# READ MIDI FILES
# -----------------------------------

notes = []

files = glob.glob("dataset/*.mid")

for file in files:

    print("Reading:", file)

    midi = converter.parse(file)

    parts = instrument.partitionByInstrument(midi)

    if parts:
        notes_to_parse = parts.parts[0].recurse()
    else:
        notes_to_parse = midi.flat.notes

    for element in notes_to_parse:

        if isinstance(element, note.Note):

            notes.append(str(element.pitch))

print("\nTotal Notes:", len(notes))

# -----------------------------------
# CONVERT NOTES TO NUMBERS
# -----------------------------------

pitchnames = sorted(set(notes))

note_to_int = dict(
    (note, number)
    for number, note in enumerate(pitchnames)
)

int_to_note = dict(
    (number, note)
    for number, note in enumerate(pitchnames)
)

# -----------------------------------
# CREATE INPUT / OUTPUT SEQUENCES
# -----------------------------------

sequence_length = 100

network_input = []
network_output = []

for i in range(0, len(notes) - sequence_length):

    sequence_in = notes[i:i + sequence_length]

    sequence_out = notes[i + sequence_length]

    network_input.append(
        [note_to_int[note] for note in sequence_in]
    )

    network_output.append(
        note_to_int[sequence_out]
    )

n_patterns = len(network_input)

print("\nTotal Patterns:", n_patterns)

# -----------------------------------
# RESHAPE INPUT
# -----------------------------------

network_input = np.reshape(
    network_input,
    (n_patterns, sequence_length, 1)
)

network_input = network_input / float(len(pitchnames))

network_output = to_categorical(network_output)

# -----------------------------------
# BUILD LSTM MODEL
# -----------------------------------

model = Sequential()

model.add(
    LSTM(
        256,
        input_shape=(
            network_input.shape[1],
            network_input.shape[2]
        ),
        return_sequences=True
    )
)

model.add(Dropout(0.2))

model.add(LSTM(256))

model.add(Dense(128))

model.add(Dropout(0.2))

model.add(
    Dense(
        len(pitchnames),
        activation='softmax'
    )
)

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam'
)

print("\nAI Model Built Successfully!")

# -----------------------------------
# TRAIN MODEL
# -----------------------------------

print("\nTraining Started...\n")

model.fit(
    network_input,
    network_output,
    epochs=100,
    batch_size=64
)

print("\nTraining Finished!")

# -----------------------------------
# SAVE MODEL
# -----------------------------------

model.save("music_model.keras")

print("\nModel Saved Successfully!")

# -----------------------------------
# GENERATE MUSIC
# -----------------------------------

start = np.random.randint(0, len(network_input)-1)

pattern = network_input[start]

prediction_output = []

print("\nGenerating Music...\n")

for note_index in range(200):

    prediction_input = np.reshape(
        pattern,
        (1, len(pattern), 1)
    )

    prediction_input = prediction_input / float(len(pitchnames))

    prediction = model.predict(
        prediction_input,
        verbose=0
    )

    prediction = prediction[0]

    # TEMPERATURE SAMPLING
    prediction = np.log(prediction + 1e-8) / 0.8

    exp_preds = np.exp(prediction)

    prediction = exp_preds / np.sum(exp_preds)

    index = np.random.choice(
        range(len(prediction)),
        p=prediction
    )

    result = int_to_note[index]

    prediction_output.append(result)

    pattern = np.append(pattern, index)

    pattern = pattern[1:]

print("\nGenerated Notes:\n")

print(prediction_output)

# -----------------------------------
# CONVERT NOTES TO MIDI
# -----------------------------------

offset = 0
output_notes = []

for pattern in prediction_output:

    try:

        new_note = note.Note(pattern)

        new_note.offset = offset

        new_note.storedInstrument = instrument.Piano()

        output_notes.append(new_note)

        offset += 0.5

    except:
        pass

midi_stream = stream.Stream(output_notes)

midi_stream.write(
    'midi',
    fp='generated_music.mid'
)

print("\nMIDI File Generated Successfully!")