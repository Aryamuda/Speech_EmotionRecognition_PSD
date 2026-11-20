# Speech Emotion Recognition Berbasis Audio Processing

**Weekly goal** — Play one minute of the argument from *Anatomy of a Fall* alongside a timeline showing who is speaking, the model's predicted emotion, and the voice's energy. Compare the predictions with what the team hears. Try a live microphone demo on Day 6 if the recorded demo works by Day 5.

## Day 1 — Agree on scope

- [ ] **Person 1 · Audio processing** — Download the RAVDESS audio-only speech files and check how the filenames encode emotion and actor.
- [ ] **Person 2 · Modeling** — Confirm the three starting labels (*neutral*, *angry*, and *sad*) with the team. Split the dataset by actor into training, validation, and test sets, keeping each actor in only one set.
- [ ] **Person 3 · Scene analysis and demo** — Choose a 45–60 second excerpt with audible changes in delivery. Mark the speaker turns and overlaps.
- [ ] **Everyone** — Agree on a shared segment table with an ID, start time, end time, and speaker for each segment. Use the same ID in feature tables, predictions, and listener labels.

## Day 2 — Build and listen

- [ ] **Person 1** — Write a function that extracts pitch and energy features from a clip. Share a sample feature table with Person 2.
- [ ] **Person 2** — Use the sample table to get a first classifier running. Train a majority-class baseline for comparison.
- [ ] **Person 3** — Cut the scene into timestamped segments, splitting a line if the delivery changes halfway through.
- [ ] **Everyone** — Listen to the segments independently before seeing model predictions. Record a label for each segment, allowing *mixed or unclear*.

## Day 3 — Run the experiment

- [ ] **Person 1** — Add mel-frequency cepstral coefficients (MFCCs). Extract both feature sets from the dataset and scene clips.
- [ ] **Person 2** — Compare pitch and energy alone with pitch, energy, and MFCCs on the same validation actors. Choose the model to carry forward.
- [ ] **Person 3** — Build the first timeline with audio playback, speaker turns, the energy curve, and listener labels.

## Day 4 — Connect the pieces

- [ ] **Person 1** — Check that the dataset and film clips use the same preprocessing. Verify that the energy curve lines up with playback.
- [ ] **Person 2** — Evaluate the chosen model on the held-out test actors and save the confusion matrix. Run the model on the film segments and share the timestamped predictions.
- [ ] **Person 3** — Add predictions to the timeline. Mark overlapping speech and listener disagreements.

## Day 5 — Finish the recorded demo

- [ ] **Person 1** — Check clip boundaries and audio playback.
- [ ] **Person 2** — Summarize how the feature sets performed and which emotions the model confused.
- [ ] **Person 3** — Lead a full-team walkthrough. Pick one moment the model captured and one it missed or listeners disagreed on. Export a backup video.

## Day 6 — Use the buffer

- [ ] **Person 1** — Fix any remaining audio issues. If the recorded demo is ready, help connect microphone input.
- [ ] **Person 2** — If the recorded demo is ready, try the same classifier on a rolling window of microphone audio with one person speaking at a time.
- [ ] **Person 3** — Prepare slides and rehearse with the recorded demo. Include the live version only if it runs reliably.

## Day 7 — Present

- [ ] **Person 1** — Explain the audio features using one line from the scene.
- [ ] **Person 2** — Use the confusion matrix to answer “How well did our classifier perform on labeled speech from held-out actors?”
- [ ] **Person 3** — Play the timeline and answer “Which changes in this performance did the model pick up?” Discuss where the model and listeners agreed or differed. If listeners heard anger in a quiet line, replay it to illustrate the difference between vocal energy and perceived emotion.
