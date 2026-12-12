# Air Guitar (phone web app)

Play guitar strings in the air with your hands, using your phone camera.
Hand tracking runs on the device (MediaPipe), so no video is ever uploaded.
Everything is included in this folder, including the hand model, and it works offline after the first visit.

## Put it online so people can try it (free, about 2 minutes)

The camera only works on https pages, so the folder has to be hosted.

**Netlify Drop (easiest):** open https://shaheed-airguitar.netlify.app/ and drag this whole folder onto the page.
You get an https link right away. Send that link to anyone.

**GitHub Pages / Cloudflare Pages:** upload the folder contents to a repository and turn on Pages. Keep the folder structure as it is.

## Using it on a phone

1. Open the link in Chrome on Android (Safari on iPhone also works).
2. Tap Start playing and allow the camera.
3. Prop the phone up sideways and stand back so both hands are in view.
4. Pinch thumb and index on both hands, pull apart, let go to lock a string. Swipe a finger across it to play.

To install it like an app: Chrome menu, then Add to Home screen (or Install app).

## Buttons

Clear, Scale (cycles A minor pentatonic, A major pentatonic, A natural minor, free), Skeleton, Photo, Fullscreen.

## Test on your laptop

    python -m http.server 8000

Then open http://localhost:8000 in Chrome. The camera works on localhost without https.

## Files

- `index.html`, `style.css`, `app.js`: the interface, camera, sound output and drawing
- `engine.js`: string and gesture logic and the plucked-string sound
- `vendor/`: MediaPipe Tasks Vision (Apache 2.0, license included)
- `models/hand_landmarker.bin`: Google's hand landmark model (the official hand_landmarker.task file)
- `sw.js`, `manifest.webmanifest`, `icons/`: offline and install support
