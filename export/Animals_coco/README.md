# Animals (COCO dataset)

Annotated with annotate-ai (AI-assisted image annotation, own project for the course).

- Images: 146 (30 of them are hand-labeled test images; the others were labeled with AI proposals that a human reviewed)
- Annotations: 1063 boxes (COCO bbox [x, y, w, h] in pixels, polygons where SAM was used)
- Categories: Bird (917), Horse (69), Dog (54), Cat (23)
- Files: `images/`, `annotations.json`, `SOURCES.csv`

## Image sources and licenses

All images come from Wikimedia Commons with a free license (CC BY-SA 4.0: 89, CC BY-SA 3.0: 16, CC0: 12, CC BY-SA 2.0: 8, CC BY 2.0: 8, CC BY 4.0: 7, CC BY 3.0: 3, Public domain: 3).
Author, source page and license of every image are in `SOURCES.csv`. When you reuse the images, follow those licenses
(attribution is required for CC BY and CC BY-SA; CC BY-SA also needs the same license for derivatives).
The annotations (boxes and masks) were made by the author of annotate-ai.
