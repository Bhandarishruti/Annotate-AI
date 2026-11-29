# Animals (COCO dataset)

Annotated with annotate-ai (AI-assisted image annotation, own project for the course).

- Images: 269 (54 of them are hand-labeled test images; the others were labeled with AI proposals that a human reviewed)
- Annotations: 1322 boxes (COCO bbox [x, y, w, h] in pixels, polygons where SAM was used)
- Categories: Bird (917), Horse (222), Dog (89), Cat (94)
- Files: `images/`, `annotations.json`, `SOURCES.csv`

## Image sources and licenses

All images come from Wikimedia Commons with a free license (CC BY-SA 4.0: 162, CC0: 27, CC BY-SA 3.0: 22, CC BY-SA 2.0: 15, CC BY 4.0: 15, CC BY 2.0: 12, Public domain: 12, CC BY 3.0: 4).
Author, source page and license of every image are in `SOURCES.csv`. When you reuse the images, follow those licenses
(attribution is required for CC BY and CC BY-SA; CC BY-SA also needs the same license for derivatives).
The annotations (boxes and masks) were made by the author of annotate-ai.
