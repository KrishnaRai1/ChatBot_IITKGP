from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import PdfFormatOption
from docling.datamodel.document import ConversionStatus
import json
from pathlib import Path


def convert_pdf(input_path: str, output_dir: str = "output", batch_size: int = 10):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Conservative pipeline options to reduce memory usage
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False               # Disable OCR first — enable only if needed
    pipeline_options.do_table_structure = True
    pipeline_options.table_structure_options.do_cell_matching = False  # Less memory
    pipeline_options.images_scale = 1.0           # Lower scale = less memory (default is 2.0)
    pipeline_options.generate_page_images = False
    pipeline_options.generate_picture_images = False

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        }
    )

    all_markdown = []
    all_json_pages = []

    # Get total pages without loading full doc
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(input_path)
    total_pages = len(pdf)
    pdf.close()
    print(f"Total pages: {total_pages}")

    for start in range(0, total_pages, batch_size):
        end = min(start + batch_size, total_pages)
        print(f"\nProcessing pages {start + 1}–{end}...")

        try:
            result = converter.convert(
                input_path,
                page_range=(start, end - 1)   # 0-indexed, inclusive
            )

            if result.status == ConversionStatus.SUCCESS or result.status == ConversionStatus.PARTIAL_SUCCESS:
                doc = result.document
                md_chunk = doc.export_to_markdown()
                all_markdown.append(f"\n\n<!-- Pages {start+1}-{end} -->\n\n{md_chunk}")
                all_json_pages.append({
                    "pages": f"{start+1}-{end}",
                    "content": doc.export_to_dict()
                })
                print(f"  ✓ Pages {start+1}-{end} done")
            else:
                print(f"  ✗ Pages {start+1}-{end} failed with status: {result.status}")

        except Exception as e:
            print(f"  ✗ Pages {start+1}-{end} error: {e}")
            # Try even smaller batch if this batch fails
            for single_page in range(start, end):
                print(f"    Retrying page {single_page + 1} individually...")
                try:
                    result = converter.convert(input_path, page_range=(single_page, single_page))
                    if result.status in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
                        doc = result.document
                        all_markdown.append(f"\n\n<!-- Page {single_page+1} -->\n\n{doc.export_to_markdown()}")
                        print(f"      ✓ Page {single_page+1} done")
                    else:
                        print(f"      ✗ Page {single_page+1} skipped")
                except Exception as e2:
                    print(f"      ✗ Page {single_page+1} failed: {e2}")

    # Write combined outputs
    md_path = output_path / "regulations_UG_corrected.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(all_markdown))
    print(f"\nMarkdown saved to: {md_path}")

    json_path = output_path / "regulations_UG_corrected.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_json_pages, f, indent=2, ensure_ascii=False)
    print(f"JSON saved to: {json_path}")

    print("\nDone.")


if __name__ == "__main__":
    input_pdf = "regulation_UG_corrected.pdf"
    convert_pdf(input_pdf, batch_size=10)  # Lower to 5 if errors persist