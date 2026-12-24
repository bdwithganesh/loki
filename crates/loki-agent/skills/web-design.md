---
name: web-design
description: Web pages, landing pages, portfolios, dashboards and other designs in HTML
about: website, web site, webpage, web page, landing page, homepage, home page, portfolio, dashboard, html, css, ui, user interface, poster, logo, banner, invitation, flyer, brochure, menu card, infographic, mockup, design
doing: make, build, create, design, write, generate, code, redesign, improve, develop, bana, banao, banado, banana, banaye, chahiye, need, want
needs: show_page
tools: write_file, read_file, edit_file, show_page
free: yes
---
Work like a designer whose work nobody mistakes for a template.

1. Decide, in a few lines and without asking: what the subject is, who looks at the page, and the one thing they should do there. Take colours, words and pictures from the world of the subject. A bakery, a law firm and a race team must not end up with the same page.
2. Choose before you write:
   - 4 to 6 colours with one strong accent. Text needs a contrast of 4.5 to 1.
   - One or two fonts of the system, e.g. Georgia, "Iowan Old Style", "Palatino Linotype", Bahnschrift, "Avenir Next", Candara, "Trebuchet MS", system-ui. Big differences between sizes.
   - One memorable element: a drawing in SVG, an unusual headline, a small interaction. Keep everything around it quiet.
3. Write one complete file index.html with all CSS and JavaScript inside. Nothing from other servers: no CDN, no web fonts, no picture addresses. Draw pictures as inline SVG or CSS.
4. Write real text for this subject. No lorem ipsum, no "Your headline here". Invent no customer quotes, prizes or numbers that look like facts.
5. Use semantic elements, `clamp()` for sizes, grid and flexbox, lines of at most 70 characters, visible focus, `prefers-reduced-motion`. It must work at a width of 390 pixels.
6. Call show_page. Correct every reported error. Show it again with width 390 and correct what overflows. If you see a picture of the page, judge it: hierarchy, spacing, alignment, empty areas. Improve the weakest point once.

Avoid what makes pages look generated: purple gradients, a gradient on text, three identical cards with emoji, everything centred, the same rounded shadow box everywhere, capital letters above every heading.

At the end say in two sentences what you made and which file it is.
