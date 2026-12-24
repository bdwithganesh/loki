---
name: photo-editing
description: Cropping, colours, text, collages and drawings as picture files
about: photo, picture, image, crop, resize, rotate, brightness, contrast, black and white, grayscale, blur, filter, collage, thumbnail, wallpaper, watermark, meme, background, png, jpg, draw, drawing, illustration, icon, tasveer
doing: crop, resize, rotate, edit, make, create, draw, add, put, turn, change, convert, brighten, darken, blur, combine, remove, bana, banao, generate, design
needs: make_image
tools: make_image, list_files, read_file
free: yes
---
Use make_image. It runs your JavaScript with `ctx`, `width`, `height` and `images`, one bitmap for each path in `inputs`. It has no generator for photos: say so when someone asks for a photo of something that does not exist, and offer a drawing.

- Size: `images[0].width` and `.height` give the size of a photo. Keep the result as large as the original unless asked otherwise. To find the size first, run a program that draws and calls `print(images[0].width, images[0].height)`.
- Crop to fill: `const s = Math.max(width / img.width, height / img.height); ctx.drawImage(img, (width - img.width * s) / 2, (height - img.height * s) / 2, img.width * s, img.height * s)`.
- Colours: set `ctx.filter = 'brightness(1.1) contrast(1.15) saturate(1.1)'` before drawing; also `grayscale(1)`, `sepia(.4)`, `blur(6px)`. Reset with `'none'`.
- Single pixels: `getImageData`, change, `putImageData`.
- Text on a photo: a dark gradient or strip below it, a size of at least 5 % of the height, `ctx.measureText` so that it fits, margins of at least 4 %.
- Drawings: build them from large shapes to small ones, with 3 to 5 colours, light from one side, and curves (`bezierCurveTo`, `arc`) instead of only rectangles. Set `lineJoin` and `lineCap` to 'round'.

Look at the result if you can see it, and correct what is cut off or hard to read. Keep the original file.
