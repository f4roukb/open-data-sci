# Python Environment — Images and Audio

Classical processing of pictures and sound, without a neural network. For pretrained models, see Deep Learning.

### Pillow
- When: opening, resizing, cropping, converting and saving images
- Package: `pillow` (import `PIL`) — installed with Matplotlib
- Docs: https://pillow.readthedocs.io/en/stable/
- Popular extras: none

### OpenCV
- When: fast image and video processing: contours, thresholds, feature matching, reading frames
- Package: `opencv-python-headless` (import `cv2`) — needs approval; this build has no windows (`cv2.imshow`), which the sandbox couldn't show
- Docs: https://docs.opencv.org/4.x/
- Popular extras: none

### scikit-image
- When: scientific image analysis on NumPy arrays: segmentation, filters, measuring regions
- Package: `scikit-image` (import `skimage`) — needs approval
- Docs: https://scikit-image.org/docs/stable/
- Popular extras: none in common use

### imageio
- When: reading and writing many image formats, animated GIFs and, with an extra, videos
- Package: `imageio` (import `imageio`) — needs approval
- Docs: https://imageio.readthedocs.io/en/stable/
- Popular extras: `ffmpeg` (videos), `pyav`

### librosa
- When: audio features: spectrograms, MFCCs, pitch, tempo
- Package: `librosa` (import `librosa`) — needs approval
- Docs: https://librosa.org/doc/latest/index.html
- Popular extras: `display` (plots)

### SoundFile
- When: reading and writing WAV, FLAC, OGG and MP3 files as arrays
- Package: `soundfile` (import `soundfile`) — needs approval
- Docs: https://python-soundfile.readthedocs.io/
- Popular extras: none in common use
