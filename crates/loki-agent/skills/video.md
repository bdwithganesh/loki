---
name: video
description: Short videos and animations as a file
about: video, animation, animated, intro, clip, gif, motion, reel, explainer, slideshow, webm, mp4, trailer, title sequence
doing: make, create, generate, build, animate, design, turn, bana, banao, banado, chahiye, need, want, render
needs: make_image
tools: make_image, list_files, read_file
free: yes
---
Use make_image with a path that ends in .webm, `seconds`, and a program that defines `function draw(t)`. It is called for every frame with the time in seconds and must draw the whole frame from `t` alone, never from the frame before.

1. Plan scenes with times first, for example 0 to 1.2 the name appears, 1.2 to 3.5 it stays, 3.5 to 4 it leaves. One idea per scene. Text stays readable for at least 1.5 seconds plus 0.3 per word.
2. Take 1280 x 720 for wide and 720 x 1280 for phones.
3. Helpers that you need: `const clamp = x => Math.min(1, Math.max(0, x)); const ease = x => 1 - Math.pow(1 - clamp(x), 3); const part = (t, from, to) => ease((t - from) / (to - from));`
4. Move few things at a time. Let elements follow each other by 0.08 to 0.15 seconds. Begin and end softly, combine movement with fading, and let something small move while text stands still.
5. Use the pictures of the user with `images[i]` and a slow zoom: scale from 1 to 1.08 over the scene.
6. Draw the background first in every frame. Keep text inside the inner 90 %.
7. If you can see pictures, look at the frames that come back and correct overlaps and text that is cut off.

There is no sound. Say so if it matters.
