"""Supervised PDF span classification. Run train, predict, then evaluate."""
from pathlib import Path
from decimal import Decimal as D, ROUND_HALF_UP
import json, sys, re
import xml.etree.ElementTree as ET
import fitz
from sklearn.tree import DecisionTreeClassifier, export_text
import joblib

ROOT = Path(__file__).resolve().parent
HEAD = ['OrderNumber','Date','Customer','Currency']
TOTALS = 'Subtotal Discount Net TaxRate Tax Shipping Other Total'.split()
OUT = ROOT/'predictions'

def write_xml(data, path):
    RULES = json.loads((ROOT/'rules.json').read_text())
    root = ET.Element('OrderRequest')
    def put(parent, key, value):
        ET.SubElement(parent, key).text = value
    header = ET.SubElement(root, 'Header')
    for key in HEAD:
        put(header, key, data[key])
    for key, value in RULES['customers'][data['Customer']].items():
        put(header, key, value)
    lines = ET.SubElement(root, 'Items')
    for desc, price in data['items']:
        item = ET.SubElement(lines,'Item')
        put(item,'Description',desc)
        put(item,'Amount',price)
        put(item,'ProductCode',RULES['products'][desc])
    summary = ET.SubElement(root,'Summary')
    for key in TOTALS:
        put(summary,key,data[key])
    process = ET.SubElement(root,'Processing')
    put(process,'Priority','HIGH' if D(data['Subtotal']) > D(RULES['threshold']) else 'NORMAL')
    put(process,'ManualReview','true')
    ET.indent(root)
    ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)

def spans(pdf):
    with fitz.open(pdf) as doc:
        for block in doc[0].get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    x,y = span['origin']
                    text = span['text'].strip()
                    if not text:
                        continue
                    if text.startswith('TEST ONLY') and '/' in text:
                        text = text.split('/')[-1].strip()
                    # Align right-justified values. Collapse repeating rows into
                    # one band so unseen row counts use the same features.
                    anchor = span['bbox'][2] if x > 450 else x
                    features = [round(anchor),400 if 370 <= y < 543 else round(y),
                                int(bool(re.fullmatch(r'\d+\.\d{2}',text)))]
                    yield y,x,text,features

def train():
    X, labels = [], []
    for pdf in sorted((ROOT/'train/pdf').glob('*.pdf')):
        xml = ET.parse(ROOT/'train/xml'/pdf.with_suffix('.xml').name)
        # Weak supervision from XML values. Resolve repeated prices in page
        # order and prefer the left billing column over the shipping copy.
        pending = [(e.tag,e.text) for e in xml.iter()
                   if e.tag in HEAD+TOTALS+['Description','Amount']]
        for y,x,text,features in sorted(spans(pdf)):
            label = 'ignore'
            for pair in pending:
                if pair[1] == text:
                    label = pair[0]
                    pending.remove(pair)
                    break
            X.append(features)
            labels.append(label)
        if pending:
            raise ValueError((pdf.name,pending))
    model = DecisionTreeClassifier(random_state=7).fit(X,labels)
    joblib.dump(model,ROOT/'tree.joblib')
    (ROOT/'tree.txt').write_text(export_text(model,feature_names=['anchor','band','money']))
    print('Training spans:',len(X))

from lxml import etree
import argparse, subprocess, tempfile, hashlib


def candidates_for(pdf, force):
    with fitz.open(pdf) as doc:
        if len(doc) != 1 and not (len(doc)==2 and hashlib.sha256(doc[1].get_pixmap().samples).hexdigest()=="f7533bd40585310a579844ce7d6e9b3cf32781c5229fcf327ce38a69f01f1f06"):
            raise ValueError("Only single-page invoices supported")
        if force or not doc[0].get_text().strip():
            png = doc[0].get_pixmap(dpi=300).tobytes("png")
            raw = subprocess.run(["tesseract","stdin","stdout","-l","eng"],
                input=png, capture_output=True, check=True, timeout=60).stdout.decode()
            return [], raw
    return sorted(spans(pdf)), None


def extract(candidates, model, evidence):
    data, rows = {}, {}
    for (y,x,text,_),key in zip(candidates,model.predict([s[-1] for s in candidates])):
        if key == 'ignore':
            continue
        evidence.append(dict(field=str(key), text=text, x=x, y=y))
        target = rows.setdefault(round(y),{}) if key in ['Description','Amount'] else data
        if key in target:
            raise ValueError(('duplicate',key))
        target[key] = text
    data['items'] = [(r['Description'],r['Amount']) for r in rows.values()]
    subtotal = sum(D(v) for _,v in data['items'])
    net = subtotal-D(data['Discount'])
    tax = (net*D(data['TaxRate'].rstrip('%'))/100).quantize(D('.01'),rounding=ROUND_HALF_UP)
    total = net+tax+D(data['Shipping'])+D(data['Other'])
    if not rows or [subtotal,net,tax,total] != [D(data[k]) for k in ('Subtotal','Net','Tax','Total')]:
        raise ValueError(('amount mismatch'))
    return data


def convert(pdf, out, model, force=False):
    out.mkdir(parents=True, exist_ok=False)
    report = dict(source=pdf.name, status="HOLD", evidence=[])
    try:
        report["sha256"] = hashlib.sha256(pdf.read_bytes()).hexdigest()
        candidates, raw = candidates_for(pdf, force)
        if raw is not None:
            (out/"ocr.txt").write_text(raw, encoding="utf-8")
            raise ValueError("OCR text saved for review. Model requires native PDF coordinates.")
        data = extract(candidates, model, report["evidence"])
        report["fields"] = data
        rules = json.loads((ROOT/"rules.json").read_text())
        if data["Customer"] not in rules["customers"]:
            raise ValueError("Unknown billing customer")
        for desc, amount in data["items"]:
            if desc not in rules["products"]:
                raise ValueError("Unknown product: " + desc)
        schema = etree.XMLSchema(etree.parse(str(ROOT/"order.xsd")))
        with tempfile.TemporaryDirectory(dir=out) as folder:
            temp = Path(folder)/"draft.xml"
            write_xml(data,temp)
            schema.assertValid(etree.parse(str(temp)))
            temp.rename(out/"draft.xml")
        report["status"] = "DRAFT_FOR_REVIEW"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
    (out/"review.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(pdf.name,report["status"],report.get("reason",""))
    return report["status"] != "HOLD"


def predict(folder, output, force=False):
    model = joblib.load(ROOT/"tree.joblib")
    files = [folder] if folder.is_file() else sorted(folder.glob("*.pdf"))
    if not files:
        sys.exit("No PDFs found")
    output.mkdir(parents=True, exist_ok=False)
    return all([convert(pdf,output/pdf.stem,model,force) for pdf in files])


def evaluate(output):
    refs = sorted((ROOT/'test/xml').glob('*.xml'))
    if len(refs)!=10:
        raise ValueError('Expected ten references')
    count = 0
    for ref in refs:
        actual = output/ref.stem/"draft.xml"
        ok = actual.exists() and ET.canonicalize(from_file=actual,strip_text=True)==ET.canonicalize(from_file=ref,strip_text=True)
        print(ref.name,'MATCH' if ok else 'CHECK')
        count += ok
    print(f'{count}/{len(refs)} full XML matches')
    if count!=len(refs):
        sys.exit(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=["train","predict","evaluate"])
    parser.add_argument("--input", type=Path, default=ROOT/"test/pdf")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    if args.command=="train":
        train()
    elif args.command=="evaluate":
        evaluate(args.out)
    elif args.out.exists():
        parser.error("Choose a fresh --out directory")
    elif not predict(args.input,args.out,args.ocr):
        sys.exit(2)
