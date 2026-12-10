"""Export PDF autonome avec graphiques vectoriels ReportLab."""
from __future__ import annotations

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, PolyLine, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether

try:
    from .core import PROFILES, number
except ImportError:
    from core import PROFILES, number

INK = colors.HexColor("#173342")
TEAL = colors.HexColor("#007F7A")
PALETTE = ["#007F7A", "#3764A0", "#CE7A32", "#8863A5", "#BF5267", "#687D3E"]


def _p(text, style):
    # ReportLab Paragraph interprets markup: imported text is always escaped.
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def _chart(report, kind="kinetics"):
    width, height = 485, 210
    d = Drawing(width, height)
    left, right, bottom, top = 52, 465, 45, 178
    data, selected = report["data"], report["selected_species"]
    ids = {s["id"] for s in selected}
    if kind == "kinetics":
        points = data["series"]
        maximum = max((p["counts"][s["id"]] for p in points for s in selected), default=0) or 1
        xmin, xmax = points[0]["time"], points[-1]["time"]
        x = lambda value: left + (value-xmin)/(xmax-xmin)*(right-left)
        y = lambda value: bottom + value/maximum*(top-bottom)
        for i in range(5):
            val = maximum*i/4
            yy = y(val)
            d.add(Line(left, yy, right, yy, strokeColor=colors.HexColor("#DCE5E9"), strokeWidth=.5))
            d.add(String(left-7, yy-3, number(val), fontName="Helvetica", fontSize=8, textAnchor="end", fillColor=INK))
        for i in range(6):
            val = xmin + (xmax-xmin)*i/5
            d.add(String(x(val), bottom-13, number(val), fontSize=8, textAnchor="middle", fillColor=INK))
        for i, species in enumerate(selected):
            color = colors.HexColor(PALETTE[i % len(PALETTE)])
            path = [(x(p["time"]), y(p["counts"][species["id"]])) for p in points]
            d.add(PolyLine(path, strokeColor=color, strokeWidth=1.8))
        d.add(String(left, top+15, "Effectif relatif (sans unité de concentration)", fontSize=9, fillColor=INK))
        d.add(String(right, 15, "Temps ("+data["time"]["unit"]+")", fontSize=9, textAnchor="end", fillColor=INK))
    else:
        items = [m for m in data["mass_distribution"] if set(m["species_ids"]) & ids]
        if not items:
            d.add(String(left, 100, "Aucune donnée de masse pour la sélection.", fontSize=10, fillColor=INK))
            return d
        maximum = max((m["abundance"] for m in items), default=0) or 1
        xmax = max((m["mass_da"] for m in items), default=0) * 1.1 or 1
        for i in range(5):
            yy = bottom+(top-bottom)*i/4
            d.add(Line(left, yy, right, yy, strokeColor=colors.HexColor("#DCE5E9"), strokeWidth=.5))
            d.add(String(left-7, yy-3, number(maximum*i/4), fontSize=8, textAnchor="end", fillColor=INK))
        for item in items:
            xx = left+item["mass_da"]/xmax*(right-left)
            yy = bottom+item["abundance"]/maximum*(top-bottom)
            d.add(Line(xx, bottom, xx, yy, strokeColor=TEAL, strokeWidth=2))
            d.add(String(xx, yy+5, number(item["mass_da"]), fontSize=7, textAnchor="middle", fillColor=INK))
        for i in range(6):
            d.add(String(left+(right-left)*i/5, bottom-13, number(xmax*i/5), fontSize=8, textAnchor="middle", fillColor=INK))
        d.add(String(left, top+15, "Abondance relative fournie (u.a.)", fontSize=9, fillColor=INK))
        d.add(String(right, 15, "Masse neutre (Da), sans conversion en m/z", fontSize=9, textAnchor="end", fillColor=INK))
    d.add(Line(left, bottom, right, bottom, strokeColor=INK, strokeWidth=.7))
    d.add(Line(left, bottom, left, top, strokeColor=INK, strokeWidth=.7))
    return d


def render_pdf(report):
    """Retourne les octets du PDF ; ne lit aucun fichier et n'accède pas au réseau."""
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=(210*mm, 297*mm), rightMargin=18*mm, leftMargin=18*mm, topMargin=20*mm, bottomMargin=18*mm, title=report["title"], author="POC indépendant - hackathon MS4ALL", pageCompression=1)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", fontName="Helvetica-Bold", fontSize=21, leading=25, textColor=INK, spaceAfter=12))
    styles.add(ParagraphStyle(name="ReportBody", fontName="Helvetica", fontSize=9, leading=13, textColor=INK, spaceAfter=7))
    styles.add(ParagraphStyle(name="ReportSmall", fontName="Helvetica", fontSize=7.6, leading=10.4, textColor=INK, spaceAfter=5, wordWrap="CJK"))
    styles.add(ParagraphStyle(name="ReportH", fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=TEAL, spaceBefore=13, spaceAfter=7, keepWithNext=True))
    styles.add(ParagraphStyle(name="ReportAlert", fontName="Helvetica", fontSize=8, leading=11, textColor=colors.HexColor("#6B4520"), backColor=colors.HexColor("#FFF3DF"), borderPadding=7, spaceAfter=12))
    body, small = styles["ReportBody"], styles["ReportSmall"]
    story = [_p("POC indépendant / sujet MS4ALL / génération de rapports", small), _p(report["title"], styles["ReportTitle"]), _p("Profil : "+PROFILES[report["profile"]]+"   -   Jeu de données : "+report["simulation_id"], body)]
    if report.get("ai", {}).get("message"):
        story.append(_p(report["ai"]["message"], small))
    if report["demo"]:
        story.append(_p("DONNÉES SYNTHÉTIQUES - démonstration du logiciel. Les chiffres ci-dessous ne décrivent pas une expérience ni une prédiction chimique validée.", styles["ReportAlert"]))
    data = report["data"]
    metadata = [[_p("Molécule", small), _p(data["molecule"]["name"] + " ("+(data["molecule"]["formula"] or "formule inconnue")+")", body)], [_p("Procédé", small), _p(data["process"], body)]]
    for key, value in data["parameters"].items():
        metadata.append([_p(key, small), _p(value, small)])
    table = Table(metadata, colWidths=[120, 365], hAlign="LEFT")
    table.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),("BACKGROUND",(0,0),(0,-1),colors.HexColor("#EDF4F5")),("LINEBELOW",(0,0),(-1,-1),.4,colors.HexColor("#DBE4E8")),("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
    story.append(table)
    story.append(_p("Limites à conserver dans toute lecture", styles["ReportH"]))
    for warning in report["warnings"]:
        story.append(_p(warning, small))
    for section in report["sections"]:
        sid = section["id"]
        introduction = [_p(section["title"], styles["ReportH"])]
        for paragraph in section["paragraphs"]:
            introduction.append(_p(paragraph, body))
        if sid in ("kinetics", "mass") and report["selected_species"]:
            introduction.append(_chart(report, sid))
            story.append(KeepTogether(introduction))
        else:
            story.extend(introduction)
        if sid in ("kinetics", "mass"):
            if report["selected_species"]:
                if sid == "kinetics":
                    for i, species in enumerate(report["selected_species"]):
                        label = _p(species["name"], small)
                        swatch = Table([["",label]],colWidths=[14,465],hAlign="LEFT")
                        swatch.setStyle(TableStyle([("BACKGROUND",(0,0),(0,0),colors.HexColor(PALETTE[i%len(PALETTE)])),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(1,0),(1,0),7),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),2)]))
                        story.append(swatch)
            else:
                story.append(_p("Aucune espèce sélectionnée.", small))
        if sid == "species":
            rows = [[_p(v, small) for v in ["Espèce", "Identité / formule", "Dernier effectif"]]]
            for species in report["selected_species"]:
                identity = "Non résolue" if species["identity_status"] == "unresolved" else "Identité déclarée"
                rows.append([_p(species["name"], small), _p(identity+" ; "+(species["formula"] or "formule inconnue"), small), _p(number(data["series"][-1]["counts"][species["id"]]), small)])
            if len(rows)>1:
                table = Table(rows,colWidths=[190,210,85],repeatRows=1,hAlign="LEFT")
                table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#EDF4F5")),("VALIGN",(0,0),(-1,-1),"TOP"),("LINEBELOW",(0,0),(-1,-1),.4,colors.HexColor("#DBE4E8")),("LEFTPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
                story.append(table)
        if sid == "reactions":
            selected = {s["id"]: s for s in report["selected_species"]}
            reactions = [r for r in data["reactions"] if r["from"] in selected and r["to"] in selected]
            for reaction in reactions:
                text = selected[reaction["from"]]["name"]+" -> "+selected[reaction["to"]]["name"]+" : "+reaction["label"]+" ("+("synthétique" if reaction["evidence"] == "synthetic" else "déclarée observée")+")"
                story.append(_p(text, small))
            if not reactions:
                story.append(_p("Aucun lien renseigné entre les espèces sélectionnées.", small))
        if sid == "sources":
            for source in data["sources"]:
                story.append(_p("["+source["id"]+"] "+source["title"]+" - "+source["kind"], small))
                if source["url"]:
                    story.append(_p(source["url"], small))
            if report["excluded_species"]:
                story.append(_p("Espèces exclues du détail : "+", ".join(s["name"] for s in report["excluded_species"]), small))
    def decorate(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#D5E2E6"))
        canvas.line(18*mm, 15*mm, 192*mm, 15*mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(INK)
        canvas.drawString(18*mm, 11*mm, "POC indépendant - MS4ALL | "+("Données synthétiques" if report["demo"] else "Données importées"))
        canvas.drawRightString(192*mm, 11*mm, "Page "+str(document.page))
        canvas.restoreState()
    doc.build(story,onFirstPage=decorate,onLaterPages=decorate)
    return output.getvalue()
