# Original paper figures

These images reproduce **Figure 1** (model architecture, PDF page 3) and **Figure 2** (scaled dot-product / multi-head attention, PDF page 4) from:

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser and Illia Polosukhin, *Attention Is All You Need* (2017), [arXiv:1706.03762v7](https://arxiv.org/pdf/1706.03762v7).

They are original paper artwork, not SIYAQ-generated diagrams or measurements of SIYAQ. The labels, topology and captions are retained. Only the surrounding page margins/body text were cropped, using Poppler at 180 dpi. Figure 1 describes the paper's architecture; SIYAQ's trained configuration uses fewer layers and a smaller width, as explained in the [paper-to-code guide](../../../docs/features/transformer/paper-to-code.md).

The permission notice on the PDF's first page permits attributed reproduction of figures/tables for scholarly or journalistic use. These figures are included for this research walkthrough under that notice; no separate open-source license or ownership of the original artwork is claimed. Attribution must remain when these images are reused.

## Provenance and reproduction

- Source URL: <https://arxiv.org/pdf/1706.03762v7>
- Retrieved: 7 December 2026.
- Source PDF SHA-256: `bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697`.
- Page geometry: 612 × 792 points; 15 PDF pages.
- Figure 1 crop at 180 dpi: x=440, y=160, width=680, height=900 pixels.
- Figure 2 crop at 180 dpi: x=260, y=160, width=1010, height=600 pixels.

Download that pinned PDF to a temporary location, then run from the repository root:

```bash
python scripts/extract_paper_figures.py --pdf /absolute/path/to/1706.03762v7.pdf --output-dir /absolute/path/to/new-figure-directory
```

The script requires system Poppler (`pdftoppm`), verifies the inspected PDF hash, and refuses existing images unless `--overwrite` is explicit. It performs no network request. The full paper is not bundled in the repository. Project-specific data-flow diagrams elsewhere in `assets/` are separately authored schematics, not figures from the paper.
