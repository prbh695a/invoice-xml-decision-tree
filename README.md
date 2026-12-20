# Invoice extraction with a decision tree

Use Python 3.12 in the extracted folder. Training is local. No model download or cloud endpoint is required.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python pipeline.py train
    python pipeline.py predict
    python pipeline.py evaluate

Train first. Load only your own locally trained tree.joblib. Predictions go into a new predictions directory. For a repeat run choose a new --out folder and pass the same folder to evaluate. To run just one PDF:

    python pipeline.py predict --input test/pdf/INV-26-016.pdf --out trial

## Architecture

1. PyMuPDF reads first-page spans. One invoice page plus the exact known rendered disclaimer is supported. A different rendering may trigger a hold. For image-only input or --ocr, install Tesseract with English data. OCR saves text for human review, never automatic XML. Mixed text and image layouts require visual review.
2. Training matches XML values to PDF spans in reading order on 001–010. The decision tree learns field labels from coordinates and amount formatting. See tree.txt. It does not learn accounting rules.
3. Prediction groups items by row and checks duplicate fields. Decimal arithmetic verifies subtotal, discounted net, half-up tax and total including shipping and other charges. rules.json maps billing customers and products, and sets HIGH priority above EUR 1000 before discount.
4. The invoice ID maps to OrderNumber, not the PO in remarks. The sample order.xsd checks the custom OrderRequest draft. This is not a standard e-invoice schema. ManualReview stays true. Review source coordinates in review.json against the original. Exit 2 indicates a hold or CLI error. No automatic release.
5. Evaluation compares canonical XML for 011–020 with test/xml. These are synthetic examples of one template. Customer and product lookups already include test entities. Reference and prediction generation share formatting conventions. Results do not establish accuracy on new templates or validate the business policy. Test unseen supplier layouts, missing lines and wrong totals before operational use.

Keep invoice reports private. 
